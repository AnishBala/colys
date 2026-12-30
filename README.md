# colys

Conversation analysis: train a small language model to turn arguments into
formal logic, with a reward that the Z3 solver can verify.

The model reads a transcript and a claim. It replies with variables, premises
(exact quotes plus formulas), a conclusion and a verdict: `entailed`,
`contradicted` or `undetermined`. Z3 works out what the formulas really imply.
Full reward needs the model, Z3 and the known answer to agree.

## Status

The code is complete and unit-tested, but **no model has been trained yet**. The
fine-tuning stage has only had an 8-step trial. The reward stage has started but
never completed a step.

## Layout (`src/colys/debate_rlvr`)

| File | Purpose |
|---|---|
| `schema.py` | Output format |
| `safe_z3.py` | Parses untrusted formulas through an allowlist and checks them |
| `reward.py` | Scores one completion |
| `proofwriter.py` | Converts ProofWriter; reports Z3 agreement |
| `dataset.py` | Builds balanced, Z3-confirmed splits |
| `prompts.py` | Model prompt |
| `evaluate.py` | Scores a model on held-out questions |
| `train.py` | LoRA training: `sft`, then `grpo` |

## Setup

Needs [uv](https://docs.astral.sh/uv/). Download
[ProofWriter](https://www.kaggle.com/datasets/mathurinache/proofwriter)
(CC BY-NC-SA, non-commercial) and extract it to `data/raw/proofwriter`.

```
uv run pytest
uv run python -m colys.debate_rlvr.dataset
```

## Training

Needs an NVIDIA GPU; defaults are sized for 6 GB. On a laptop, plug it in and
turn sleep off. Run in order:

```
uv run --group train python -m colys.debate_rlvr.evaluate --name base
uv run --group train python -m colys.debate_rlvr.train sft
uv run --group train python -m colys.debate_rlvr.evaluate --name sft --adapter data/models/sft
uv run --group train python -m colys.debate_rlvr.train grpo --adapter data/models/sft
uv run --group train python -m colys.debate_rlvr.evaluate --name grpo --adapter data/models/grpo
```

After an interruption, rerun a training command with `--resume` once it has
saved a checkpoint. Tune settings on the dev split, which is the default. For
final numbers, add `--data data/processed/test.jsonl`.

## Reading the results

- `reward`, `correct`: average reward, and share earning full reward.
- `verdict_right`: share with the right verdict, proven or not.
- `faithful`: share whose formulas mean the same as the reference. If reward
  rises while this falls, the model is gaming the reward. It expects the
  reference's variable names, so it undercounts sound answers that use others.

## Known limits

- ProofWriter is synthetic. Nothing here has been tested on real debates yet.
- Z3 checks logic, not whether a formula captures what the speaker meant.
