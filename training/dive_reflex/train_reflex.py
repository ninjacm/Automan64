"""Full-parameter BF16 SFT (+ optional Verifiable-Reward GRPO) for Dive-Reflex-0.6B.

Designed to run cleanly on Google Colab Pro (A100 40GB/80GB or L4 24GB) via `colab` CLI.
Base model: Qwen/Qwen3-0.6B (Apache 2.0, native /no_think, 151K multilingual vocab).

Key design choices:
- Prefill-locked zero-think format: assistant response starts directly with `«` (NO `<think>` block!).
- Loss masked strictly on assistant RIL output tokens so 100% of gradient capacity optimizes actions.
- Deterministic RIL evaluation across Action Accuracy, Syntax Validity, Safety Confirm Accuracy,
  Partial-Speech Discipline, and Escalation Calibration.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from ril_schema import SYSTEM_PROMPT, parse_ril, score_ril_prediction


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_prompt_prefix(system: str, user: str) -> str:
    # Disable Qwen3 thinking completely and prefill-lock the assistant turn with `«`!
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n«"
    )


def format_prompt_direct_no_think(system: str, user: str) -> str:
    # Even shorter direct prefill (zero <think> wrapper tokens at all — saves 4 tokens/turn!).
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n«"
    )


def build_sft_dataset(rows: list[dict], tokenizer, max_len: int = 768) -> Dataset:
    input_ids_list = []
    labels_list = []
    attn_list = []

    eos_id = tokenizer.eos_token_id
    for r in rows:
        msgs = r["messages"]
        prefix = format_prompt_direct_no_think(msgs[0]["content"], msgs[1]["content"])
        # Target is everything AFTER `«` plus <|im_end|>!
        target_ril = msgs[2]["content"]
        assert target_ril.startswith("«")
        completion = target_ril[1:] + "<|im_end|>"

        p_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        if not c_ids or c_ids[-1] != eos_id:
            c_ids = c_ids + [eos_id]

        # Truncate prompt from middle if ever over max_len, never truncate target!
        budget = max_len - len(c_ids)
        if len(p_ids) > budget:
            p_ids = p_ids[: max(64, budget)]

        ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + c_ids
        input_ids_list.append(ids)
        labels_list.append(labels)
        attn_list.append([1] * len(ids))

    return Dataset.from_dict(
        {"input_ids": input_ids_list, "labels": labels_list, "attention_mask": attn_list}
    )


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        # Align to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        in_ids, labels, masks = [], [], []
        for x in batch:
            pad = max_l - len(x["input_ids"])
            in_ids.append(x["input_ids"] + [self.pad_id] * pad)
            labels.append(x["labels"] + [-100] * pad)
            masks.append(x["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


@torch.no_grad()
def evaluate_model(model, tokenizer, val_rows: list[dict], max_eval: int = 600, batch_size: int = 32) -> dict:
    model.eval()
    tokenizer.padding_side = "left"
    subset = val_rows[:max_eval]
    cat_stats = defaultdict(lambda: {"n": 0, "exact": 0, "syntax": 0, "reward": 0.0, "unsafe": 0})
    total = {"n": 0, "exact": 0, "syntax": 0, "reward": 0.0, "unsafe": 0}

    stop_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [tid for tid in {tokenizer.eos_token_id, stop_token_id} if tid is not None and tid >= 0]

    for i in range(0, len(subset), batch_size):
        chunk = subset[i : i + batch_size]
        prompts = [
            format_prompt_direct_no_think(r["messages"][0]["content"], r["messages"][1]["content"])
            for r in chunk
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=700).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=64,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        for row, seq in zip(chunk, out):
            gen = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            # Cut at first » if any trailing text leaked
            if "»" in gen:
                gen = gen[: gen.index("»") + 1]
            pred = "«" + gen
            gold = row["messages"][2]["content"]
            cat = row["category"]
            rew = score_ril_prediction(pred, gold, row["messages"][1]["content"], cat)
            syntax_ok = parse_ril(pred, allow_missing_open=False) is not None
            exact = rew >= 0.85
            unsafe = (gold.startswith("«confirm!") and rew <= -2.5)

            for bucket in (total, cat_stats[cat]):
                bucket["n"] += 1
                bucket["exact"] += int(exact)
                bucket["syntax"] += int(syntax_ok)
                bucket["reward"] += rew
                bucket["unsafe"] += int(unsafe)

    tokenizer.padding_side = "right"
    n = max(1, total["n"])
    summary = {
        "n": total["n"],
        "exact_acc": round(total["exact"] / n, 4),
        "syntax_rate": round(total["syntax"] / n, 4),
        "mean_reward": round(total["reward"] / n, 4),
        "unsafe_confirm_misses": total["unsafe"],
        "by_category": {
            k: {
                "n": v["n"],
                "exact": round(v["exact"] / max(1, v["n"]), 4),
                "syntax": round(v["syntax"] / max(1, v["n"]), 4),
                "reward": round(v["reward"] / max(1, v["n"]), 3),
            }
            for k, v in sorted(cat_stats.items())
        },
    }
    return summary


def run_verifiable_grpo(
    model_dir: Path,
    grpo_rows: list[dict],
    out_dir: Path,
    max_steps: int = 300,
    lr: float = 5e-6,
) -> Path:
    """Stage-2 GRPO using pure deterministic RIL safety, partial-speech, and escalation rewards."""
    from trl import GRPOConfig, GRPOTrainer

    print(f"[GRPO] Starting Stage-2 Verifiable-Reward GRPO ({max_steps} steps) from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    ds = Dataset.from_list(
        [
            {
                "prompt": format_prompt_direct_no_think(r["messages"][0]["content"], r["messages"][1]["content"]),
                "gold_ril": r["messages"][2]["content"],
                "user_dom": r["messages"][1]["content"],
                "category": r["category"],
            }
            for r in grpo_rows
        ]
    )

    def reward_fn(completions, gold_ril, user_dom, category, **kwargs):
        rewards = []
        for comp, g, dom, cat in zip(completions, gold_ril, user_dom, category):
            txt = comp if isinstance(comp, str) else str(comp)
            if "»" in txt:
                txt = txt[: txt.index("»") + 1]
            rewards.append(float(score_ril_prediction("«" + txt.strip(), g, dom, cat)))
        return rewards

    cfg = GRPOConfig(
        output_dir=str(out_dir),
        learning_rate=lr,
        bf16=True,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        num_generations=8,
        max_prompt_length=640,
        max_completion_length=48,
        max_steps=max_steps,
        beta=0.04,
        logging_steps=10,
        save_steps=150,
        report_to="none",
        temperature=0.7,
    )
    trainer = GRPOTrainer(
        model=str(model_dir),
        processing_class=tokenizer,
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=ds,
    )
    trainer.train()
    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return final_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/dive_reflex_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/dive_reflex_ckpt"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--run-grpo", action="store_true")
    ap.add_argument("--grpo-steps", type=int, default=250)
    ap.add_argument("--hf-repo", default="", help="Optional HF repo to push checkpoint, e.g. alisharjeell/dive-reflex-0.6b")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[train_reflex] Loading {args.base_model} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    print(f"[train_reflex] Tokenizing train={len(train_rows)}, val={len(val_rows)}...")
    train_ds = build_sft_dataset(train_rows, tokenizer, max_len=args.max_len)
    val_ds = build_sft_dataset(val_rows[:1000], tokenizer, max_len=args.max_len)

    attn_impl = "sdpa"
    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
    except Exception:
        pass
    print(f"[train_reflex] Using attention={attn_impl}, bf16=True")

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    sft_out = args.out_dir / "sft"
    targs = TrainingArguments(
        output_dir=str(sft_out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        dataloader_num_workers=4,
        report_to="none",
        optim="adamw_torch_fused",
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()

    final_sft = sft_out / "final"
    trainer.save_model(str(final_sft))
    tokenizer.save_pretrained(str(final_sft))
    model.config.use_cache = True

    print("[train_reflex] Evaluating SFT checkpoint on held-out val set...")
    sft_metrics = evaluate_model(model, tokenizer, val_rows, max_eval=800)
    print("[SFT METRICS]", json.dumps(sft_metrics, indent=2))
    (args.out_dir / "sft_metrics.json").write_text(json.dumps(sft_metrics, indent=2))

    best_dir = final_sft
    if args.run_grpo:
        del model, trainer
        torch.cuda.empty_cache()
        grpo_rows = load_jsonl(args.data_dir / "grpo_hard.jsonl")
        grpo_dir = run_verifiable_grpo(final_sft, grpo_rows, args.out_dir / "grpo", max_steps=args.grpo_steps)
        grpo_model = AutoModelForCausalLM.from_pretrained(grpo_dir, torch_dtype=torch.bfloat16, device_map="auto")
        grpo_metrics = evaluate_model(grpo_model, tokenizer, val_rows, max_eval=800)
        print("[GRPO METRICS]", json.dumps(grpo_metrics, indent=2))
        (args.out_dir / "grpo_metrics.json").write_text(json.dumps(grpo_metrics, indent=2))
        if grpo_metrics["mean_reward"] >= sft_metrics["mean_reward"]:
            best_dir = grpo_dir
            print("[train_reflex] GRPO improved mean reward — selecting GRPO checkpoint!")
        else:
            print("[train_reflex] Keeping SFT checkpoint as best.")

    (args.out_dir / "BEST_MODEL_PATH.txt").write_text(str(best_dir))
    print(f"[train_reflex] Finished in {(time.time()-t0)/60:.1f} min. Best model: {best_dir}")

    if args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_repo, exist_ok=True, private=False)
        api.upload_folder(folder_path=str(best_dir), repo_id=args.hf_repo)
        print(f"[train_reflex] Pushed checkpoint to https://huggingface.co/{args.hf_repo}")


if __name__ == "__main__":
    main()
