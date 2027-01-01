"""Train a LoRA adapter: first on worked examples, then with the Z3 reward.

    uv run --group train python -m colys.debate_rlvr.train sft
    uv run --group train python -m colys.debate_rlvr.train grpo --adapter data/models/sft

Both stages checkpoint as they go. Add --resume to continue after an interruption.
Defaults are sized for a 6 GB GPU.
"""

import argparse
from collections import Counter
from pathlib import Path

from .dataset import OUTPUT_DIR, Row, read_rows
from .evaluate import MAX_NEW_TOKENS, load_base, render_prompt
from .reward import Outcome, compute_reward

MODELS_DIR = Path("data/models")


def z3_reward(
    completions: list[str],
    verdict: list[str],
    transcript: list[str],
    log_metric=None,
    **_: object,
) -> list[float]:
    """Reward function in the form TRL's GRPOTrainer calls."""
    results = [
        compute_reward(c, v, t)
        for c, v, t in zip(completions, verdict, transcript, strict=True)
    ]
    if log_metric:
        counts = Counter(r.outcome for r in results)
        for outcome in Outcome:
            log_metric(f"outcome/{outcome}", counts[outcome] / len(results))
    return [r.score for r in results]


def _records(rows: list[Row], tokenizer) -> list[dict[str, str]]:
    return [
        {
            "prompt": render_prompt(tokenizer, r.transcript, r.claim),
            "completion": r.completion,
            "verdict": r.verdict,
            "transcript": r.transcript,
        }
        for r in rows
    ]


def train_sft(args: argparse.Namespace) -> None:
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = load_base()
    records = _records(read_rows(args.data)[: args.limit], tokenizer)
    data = Dataset.from_list(records).select_columns(["prompt", "completion"])
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data,
        peft_config=LoraConfig(
            r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
        args=SFTConfig(
            output_dir=str(args.output),
            max_length=1536,
            # 16 examples per update. One at a time is fastest on 6 GB.
            per_device_train_batch_size=args.batch_size or 1,
            gradient_accumulation_steps=16 // (args.batch_size or 1),
            gradient_checkpointing=True,
            learning_rate=args.lr or 2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=20,
            num_train_epochs=1,
            max_steps=args.steps or -1,
            bf16=True,
            logging_steps=5,
            save_steps=50,
            save_total_limit=2,
            report_to="none",
        ),
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(args.output))


def train_grpo(args: argparse.Namespace) -> None:
    from datasets import Dataset
    from peft import PeftModel
    from trl import GRPOConfig, GRPOTrainer

    if not args.adapter:
        raise SystemExit("grpo needs --adapter, the output of the sft stage")
    model, tokenizer = load_base()
    records = _records(read_rows(args.data)[: args.limit], tokenizer)
    data = Dataset.from_list(records).remove_columns("completion")
    trainer = GRPOTrainer(
        model=PeftModel.from_pretrained(model, args.adapter, is_trainable=True),
        processing_class=tokenizer,
        reward_funcs=z3_reward,
        train_dataset=data,
        args=GRPOConfig(
            output_dir=str(args.output),
            num_generations=8,
            # 32 completions (four prompts) per update, generated and trained on
            # in smaller batches: larger ones spill out of 6 GB of video memory.
            generation_batch_size=args.generation_batch,
            per_device_train_batch_size=args.batch_size or 2,
            gradient_accumulation_steps=32 // (args.batch_size or 2),
            max_completion_length=MAX_NEW_TOKENS,
            temperature=1.0,
            gradient_checkpointing=True,
            learning_rate=args.lr or 2e-5,
            lr_scheduler_type="constant_with_warmup",
            warmup_steps=5,
            max_steps=args.steps or 150,
            bf16=True,
            logging_steps=1,
            save_steps=10,
            save_total_limit=2,
            report_to="none",
        ),
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(args.output))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a LoRA adapter")
    parser.add_argument("stage", choices=["sft", "grpo"])
    parser.add_argument("--adapter", type=Path, help="starting adapter, for grpo")
    parser.add_argument("--data", type=Path, default=OUTPUT_DIR / "train.jsonl")
    parser.add_argument("--output", type=Path, help="default: data/models/STAGE")
    parser.add_argument("--limit", type=int, help="use only the first N rows")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--generation-batch", type=int, default=16, help="for grpo")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output = args.output or MODELS_DIR / args.stage
    {"sft": train_sft, "grpo": train_grpo}[args.stage](args)


if __name__ == "__main__":
    main()
