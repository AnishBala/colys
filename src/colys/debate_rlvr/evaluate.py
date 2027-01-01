"""Score a model on held-out questions.

    uv run --group train python -m colys.debate_rlvr.evaluate --name base
    uv run --group train python -m colys.debate_rlvr.evaluate --name sft --adapter DIR
"""

import argparse
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import ValidationError

from .dataset import OUTPUT_DIR, Row, read_rows
from .prompts import build_messages
from .reward import Outcome, compute_reward, parse_completion
from .safe_z3 import FormulaError, equivalent
from .schema import DebateAnalysis

MODEL = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 704  # longest reference completion is 654
RESULTS_DIR = Path("data/results")


@dataclass(frozen=True)
class Score:
    outcome: str
    reward: float
    verdict_right: bool  # stated verdict matches the label, proven or not
    faithful: bool


def score(completion: str, row: Row) -> Score:
    result = compute_reward(completion, row.verdict, row.transcript)
    try:
        analysis = parse_completion(completion)
    except ValidationError:
        return Score(result.outcome, result.score, False, False)
    reference = DebateAnalysis.model_validate_json(row.completion)
    return Score(
        outcome=result.outcome,
        reward=result.score,
        verdict_right=analysis.verdict == reference.verdict,
        faithful=is_faithful(analysis, reference),
    )


def is_faithful(analysis: DebateAnalysis, reference: DebateAnalysis) -> bool:
    """Whether the formulas mean the same as the reference ones.

    This catches logic that earns reward without matching the text. It relies on
    the reference's variable names, so a sound analysis using other names fails.
    """
    sorts = {v.name: v.sort for v in (*analysis.variables, *reference.variables)}
    try:
        return bool(
            equivalent(
                sorts, [analysis.conclusion.formula], [reference.conclusion.formula]
            )
            and equivalent(
                sorts,
                [p.formula for p in analysis.premises],
                [p.formula for p in reference.premises],
            )
        )
    except FormulaError:
        return False


def summarise(scores: Sequence[Score]) -> dict[str, object]:
    n = len(scores)
    outcomes = Counter(s.outcome for s in scores)
    return {
        "n": n,
        "reward": round(sum(s.reward for s in scores) / n, 4),
        "correct": round(outcomes[Outcome.CORRECT] / n, 4),
        "verdict_right": round(sum(s.verdict_right for s in scores) / n, 4),
        "faithful": round(sum(s.faithful for s in scores) / n, 4),
        "outcomes": dict(outcomes.most_common()),
    }


def render_prompt(tokenizer, transcript: str, claim: str) -> str:
    return tokenizer.apply_chat_template(
        build_messages(transcript, claim),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate(
    model, tokenizer, prompts: list[str], batch_size: int
) -> Iterator[tuple[int, str]]:
    """Greedy completions as (prompt index, text), longest prompts first."""
    import torch

    tokenizer.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        inputs = tokenizer(
            [prompts[i] for i in batch], return_tensors="pt", padding=True
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
            )
        texts = tokenizer.batch_decode(
            output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        yield from zip(batch, texts)


def load_base():
    """The untrained model and its tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # By default, transformers may fetch and run optimised layers from the Hub.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, use_kernels=False
    )
    return model, AutoTokenizer.from_pretrained(MODEL)


def load_model(adapter: Path | None):
    model, tokenizer = load_base()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.to("cuda").eval(), tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a model on held-out questions")
    parser.add_argument("--name", required=True, help="name for the result files")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--data", type=Path, default=OUTPUT_DIR / "dev.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()

    rows = read_rows(args.data)[: args.limit]
    model, tokenizer = load_model(args.adapter)
    prompts = [render_prompt(tokenizer, r.transcript, r.claim) for r in rows]

    scores: dict[int, Score] = {}
    stem = f"{args.name}-{args.data.stem}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / f"{stem}.jsonl").open("w", encoding="utf-8") as out:
        for i, text in generate(model, tokenizer, prompts, args.batch_size):
            scores[i] = score(text, rows[i])
            record = {"id": rows[i].id} | asdict(scores[i]) | {"completion": text}
            out.write(json.dumps(record) + "\n")
            out.flush()

    summary = {"overall": summarise(list(scores.values()))}
    for source in sorted({r.source for r in rows}):
        summary[source] = summarise(
            [s for i, s in scores.items() if rows[i].source == source]
        )
    text = json.dumps(summary, indent=2)
    (RESULTS_DIR / f"{stem}.summary.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
