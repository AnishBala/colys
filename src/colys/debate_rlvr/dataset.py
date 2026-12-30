"""Build balanced train/dev/test sets from ProofWriter.

    uv run python -m colys.debate_rlvr.dataset

Only questions where Z3 confirms ProofWriter's label are kept. ProofWriter makes
its false questions by negating provable statements, so "not" in a question
nearly gives the label away. Sampling is therefore balanced over verdict and
negation together.
"""

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from .proofwriter import Example, convert_theory, z3_outcome
from .schema import Verdict

PROOFWRITER_DIR = Path("data/raw/proofwriter/proofwriter-dataset-V2020.12.1/OWA")
OUTPUT_DIR = Path("data/processed")
SOURCES = ("depth-1", "depth-2", "depth-3", "depth-5")
MAX_COMPLETION_CHARS = 2400  # keeps completions within a small model's budget

type Stratum = tuple[Verdict, bool]  # (label, claim is negated)
STRATA: tuple[Stratum, ...] = tuple(product(Verdict, (False, True)))


@dataclass(frozen=True)
class Row:
    id: str
    source: str
    depth: int
    negated: bool
    verdict: str
    transcript: str
    claim: str
    completion: str  # reference DebateAnalysis as JSON


def read_rows(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as lines:
        return [Row(**json.loads(line)) for line in lines]


def write_rows(path: Path, rows: Iterable[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(asdict(row)) + "\n" for row in rows)


def sample_rows(path: Path, per_stratum: int, seed: int = 0) -> list[Row]:
    """Up to ``per_stratum`` rows for each stratum, at most one per theory."""
    rng = random.Random(seed)
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    rng.shuffle(lines)
    needed = Counter(dict.fromkeys(STRATA, per_stratum))
    rows = []
    for line in lines:
        if not needed.total():
            break
        candidates = list(_usable(convert_theory(json.loads(line))))
        rng.shuffle(candidates)
        # Scarcest stratum first, or common ones would use up its theories.
        candidates.sort(key=lambda e: -needed[_stratum(e)])
        for example in candidates:
            stratum = _stratum(example)
            if needed[stratum] and z3_outcome(example.analysis) == stratum[0]:
                needed[stratum] -= 1
                rows.append(_row(example, path.parent.name))
                break
    return rows


def _usable(items: Iterable[object]) -> Iterator[Example]:
    for item in items:
        if isinstance(item, Example):
            if len(item.analysis.model_dump_json()) <= MAX_COMPLETION_CHARS:
                yield item


def _stratum(example: Example) -> Stratum:
    analysis = example.analysis
    return analysis.verdict, analysis.conclusion.formula.startswith("not ")


def _row(example: Example, source: str) -> Row:
    verdict, negated = _stratum(example)
    return Row(
        id=example.id,
        source=source,
        depth=example.depth,
        negated=negated,
        verdict=verdict.value,
        transcript=example.transcript,
        claim=example.analysis.conclusion.text,
        completion=example.analysis.model_dump_json(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced ProofWriter splits")
    parser.add_argument("--train", type=int, default=9600)
    parser.add_argument("--dev", type=int, default=240)
    parser.add_argument("--test", type=int, default=480)
    parser.add_argument("--input", type=Path, default=PROOFWRITER_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    cells = len(SOURCES) * len(STRATA)
    with ProcessPoolExecutor() as pool:
        for split in ("train", "dev", "test"):
            paths = [args.input / s / f"meta-{split}.jsonl" for s in SOURCES]
            counts = [getattr(args, split) // cells] * len(paths)
            rows = [r for part in pool.map(sample_rows, paths, counts) for r in part]
            random.Random(0).shuffle(rows)
            write_rows(args.output / f"{split}.jsonl", rows)
            print(f"{split}: {len(rows)} rows")
            for key, n in sorted(Counter((r.verdict, r.negated) for r in rows).items()):
                print(f"  {key[0]:<13} negated={key[1]!s:<6} {n}")


if __name__ == "__main__":
    main()
