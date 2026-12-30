"""Verifiable reward for debate analyses."""

import re
from dataclasses import dataclass
from enum import StrEnum

from pydantic import ValidationError

from .safe_z3 import CheckStatus, FormulaError, check_argument
from .schema import DebateAnalysis, Verdict

MAX_COMPLETION_CHARS = 100_000

_FENCED_JSON = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)```", re.DOTALL)


class Outcome(StrEnum):
    INVALID_OUTPUT = "invalid_output"  # not JSON, or does not match the schema
    INVALID_FORMULA = "invalid_formula"
    UNGROUNDED_QUOTE = "ungrounded_quote"
    DEGENERATE = "degenerate"  # logic is vacuous; see detail
    SOLVER_UNKNOWN = "solver_unknown"
    VERDICT_NOT_PROVEN = "verdict_not_proven"  # stated verdict disagrees with Z3
    WRONG_VERDICT = "wrong_verdict"  # agrees with Z3 but not with the gold label
    CORRECT = "correct"


SCORES = {
    Outcome.INVALID_OUTPUT: 0.0,
    Outcome.INVALID_FORMULA: 0.0,
    Outcome.UNGROUNDED_QUOTE: 0.0,
    Outcome.DEGENERATE: 0.1,
    Outcome.SOLVER_UNKNOWN: 0.1,
    Outcome.VERDICT_NOT_PROVEN: 0.1,
    Outcome.WRONG_VERDICT: 0.3,
    Outcome.CORRECT: 1.0,
}


@dataclass(frozen=True)
class RewardResult:
    outcome: Outcome
    detail: str = ""

    @property
    def score(self) -> float:
        return SCORES[self.outcome]


def compute_reward(
    completion: str, gold: Verdict | str, transcript: str | None = None
) -> RewardResult:
    """Score a completion: bare JSON, or text whose last fenced block is JSON.

    Full reward needs the stated verdict, Z3's verdict and ``gold`` to agree.
    If ``transcript`` is given, every premise quote must appear in it.
    A bad completion never raises; an invalid ``gold`` does.
    """
    gold = Verdict(gold)

    if len(completion) > MAX_COMPLETION_CHARS:
        return RewardResult(Outcome.INVALID_OUTPUT, "completion is too long")
    try:
        analysis = parse_completion(completion)
    except ValidationError as exc:
        return RewardResult(Outcome.INVALID_OUTPUT, str(exc))

    if transcript is not None:
        haystack = _normalise(transcript)
        for premise in analysis.premises:
            if _normalise(premise.quote) not in haystack:
                return RewardResult(Outcome.UNGROUNDED_QUOTE, premise.quote)

    try:
        check = check_argument(
            {v.name: v.sort for v in analysis.variables},
            [p.formula for p in analysis.premises],
            analysis.conclusion.formula,
        )
    except FormulaError as exc:
        return RewardResult(Outcome.INVALID_FORMULA, str(exc))

    if check.status is CheckStatus.UNKNOWN:
        return RewardResult(Outcome.SOLVER_UNKNOWN)
    if check.status is not CheckStatus.OK:
        return RewardResult(Outcome.DEGENERATE, check.status.value)

    detail = f"stated={analysis.verdict} solver={check.verdict} gold={gold}"
    if analysis.verdict != check.verdict:
        return RewardResult(Outcome.VERDICT_NOT_PROVEN, detail)
    if analysis.verdict != gold:
        return RewardResult(Outcome.WRONG_VERDICT, detail)
    return RewardResult(Outcome.CORRECT, detail)


def parse_completion(completion: str) -> DebateAnalysis:
    """Read bare JSON or the last fenced block. Raises pydantic.ValidationError."""
    blocks = _FENCED_JSON.findall(completion)
    return DebateAnalysis.model_validate_json(blocks[-1] if blocks else completion)


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()
