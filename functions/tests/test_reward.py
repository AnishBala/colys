import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from colys.debate_rlvr.reward import Outcome, compute_reward
from colys.debate_rlvr.safe_z3 import (
    CheckResult,
    CheckStatus,
    FormulaError,
    check_argument,
)
from colys.debate_rlvr.schema import DebateAnalysis, Sort, Verdict

TRANSCRIPT = """Ana: If we raise the tax, emissions will fall.
Ben: Fine, and we   are raising the tax."""

SORTS = {
    "p": Sort.BOOL,
    "q": Sort.BOOL,
    "r": Sort.BOOL,
    "n": Sort.INT,
    "m": Sort.INT,
    "x": Sort.REAL,
}


def payload(premises=("Implies(p, q)", "p"), conclusion="q", verdict="entailed"):
    quotes = ["If we raise the tax, emissions will fall.", "we are raising the tax"]
    return {
        "variables": [
            {"name": "p", "sort": "bool", "meaning": "the tax is raised"},
            {"name": "q", "sort": "bool", "meaning": "emissions fall"},
        ],
        "premises": [
            {"speaker": "Ana", "quote": quotes[i % 2], "formula": f}
            for i, f in enumerate(premises)
        ],
        "conclusion": {"text": "Emissions will fall", "formula": conclusion},
        "verdict": verdict,
    }


def reward(data, gold="entailed", transcript=TRANSCRIPT):
    return compute_reward(json.dumps(data), gold, transcript)


# --- schema ---


def test_schema_round_trip():
    analysis = DebateAnalysis.model_validate_json(json.dumps(payload()))
    assert analysis.verdict is Verdict.ENTAILED
    assert DebateAnalysis.model_validate_json(analysis.model_dump_json()) == analysis


@pytest.mark.parametrize(
    "change",
    [
        {"verdict": "maybe"},
        {"premises": []},
        {"variables": []},
        {"extra": 1},
        {"variables": [{"name": "p", "sort": "bool", "meaning": "a"}] * 2},
        {"variables": [{"name": "And", "sort": "bool", "meaning": "a"}]},
        {"variables": [{"name": "lambda", "sort": "bool", "meaning": "a"}]},
        {"variables": [{"name": "a b", "sort": "bool", "meaning": "a"}]},
        {"variables": [{"name": "p", "sort": "string", "meaning": "a"}]},
    ],
)
def test_schema_rejects(change):
    with pytest.raises(ValidationError):
        DebateAnalysis.model_validate_json(json.dumps(payload() | change))


# --- safe z3 ---


@pytest.mark.parametrize(
    ("premises", "conclusion", "expected"),
    [
        (["Implies(p, q)", "p"], "q", Verdict.ENTAILED),
        (["Implies(p, q)", "not q"], "p", Verdict.CONTRADICTED),
        # Affirming the consequent
        (["Implies(p, q)", "q"], "p", Verdict.UNDETERMINED),
        (["p or q", "Not(p)"], "q", Verdict.ENTAILED),
        (["Iff(p, q)", "And(q, r)"], "p", Verdict.ENTAILED),
        (["(p == q) and (q != r)", "r"], "p", Verdict.CONTRADICTED),
        (["0 < n < 2"], "n + m == m + 1 and n > -5 and m > 3", Verdict.UNDETERMINED),
        (["n > 1", "n < 4", "n != 2"], "n == 3", Verdict.ENTAILED),
        # Same bounds over the reals leave room for other values
        (["x > 1", "x < 4", "x != 2"], "x == 3", Verdict.UNDETERMINED),
        (["2 * n - 1 >= 9"], "n >= 4", Verdict.ENTAILED),
        # Decimals are exact: 0.1 + 0.2 == 0.3
        (["x == 0.1 + 0.2", "p"], "x == 0.3 and p", Verdict.ENTAILED),
        # Division of ints is exact, not truncating
        (["n == 1", "p"], "n / 2 == 0.5 and p", Verdict.ENTAILED),
        (["n == 1", "p"], "n / 2 == 0", Verdict.CONTRADICTED),
    ],
)
def test_verdicts(premises, conclusion, expected):
    assert check_argument(SORTS, premises, conclusion) == CheckResult(
        CheckStatus.OK, expected
    )


@pytest.mark.parametrize(
    ("premises", "conclusion", "expected"),
    [
        (["p", "not p"], "q", CheckStatus.INCONSISTENT_PREMISES),
        (["p"], "q or not q", CheckStatus.TRIVIAL_CONCLUSION),
        (["p"], "n > n", CheckStatus.TRIVIAL_CONCLUSION),
        (["p", "q"], "not not q", CheckStatus.CIRCULAR),
        (["n > 3"], "n <= 3", CheckStatus.CIRCULAR),
    ],
)
def test_degenerate_arguments(premises, conclusion, expected):
    assert check_argument(SORTS, premises, conclusion).status is expected


@pytest.mark.parametrize(
    "formula",
    [
        "",
        "p and",
        "__import__('os').system('echo hi')",
        "__import__(p)",
        "p.__class__",
        "exec(p)",
        "[p for p in q]",
        "(lambda: p)()",
        "(p := q)",
        "p if q else r",
        "p\nq",
        "p, q",
        "undeclared",
        "ｐ",  # full-width p, which Python would normalise to p
        "n",
        "p + 1 == 2",
        "p < q",
        "p == n",
        "n == True",
        "n and p",
        "And(p)",
        "Implies(p, q, r)",
        "And(*p)",
        "And(p, q, r=p)",
        "n * m == 6",
        "n ** 2 == 4",
        "9 ** 9 ** 9 ** 9 == n",
        "n // 2 == 1",
        "n / 0 == 1",
        "n / m == 1",
        "x == 1e999999999",
        "x == 1j",
        "n == 0xff",
        "n == " + "9" * 100,
        "p in q",
        "p is q",
        "not " * 100 + "p",
        "(" * 240 + "p" + ")" * 240,
        "p and " * 200 + "p",
    ],
)
def test_unsafe_or_ill_typed_formulas_are_rejected(formula):
    with pytest.raises(FormulaError):
        check_argument(SORTS, [formula], "q")
    with pytest.raises(FormulaError):
        check_argument(SORTS, ["q"], formula)


@pytest.mark.parametrize("limits", [{"timeout_ms": 0}, {"rlimit": 1}])
def test_resource_limits_give_unknown(limits):
    result = check_argument(
        SORTS, ["3*n + 5*m == 7", "n > 2 or m > 9"], "n - m > 4", **limits
    )
    assert result == CheckResult(CheckStatus.UNKNOWN)


# --- reward ---


def test_correct_analysis_gets_full_reward():
    result = reward(payload())
    assert (result.outcome, result.score) == (Outcome.CORRECT, 1.0)


def test_last_fenced_block_is_scored():
    good, bad = json.dumps(payload(), indent=2), json.dumps(payload(verdict="maybe"))
    text = f"Draft:\n```json\n{bad}\n```\nFinal:\n```json\n{good}\n```\nDone."
    assert compute_reward(text, "entailed", TRANSCRIPT).outcome is Outcome.CORRECT


@pytest.mark.parametrize(
    "completion",
    ["", "no json", "{", "null", "[]", "{}", "[" * 50_000, "x" * 200_000, "\x00"],
)
def test_garbage_scores_zero_without_raising(completion):
    result = compute_reward(completion, "entailed")
    assert (result.outcome, result.score) == (Outcome.INVALID_OUTPUT, 0.0)


@pytest.mark.parametrize(
    ("data", "gold", "outcome"),
    [
        (payload(premises=["p.q"]), "entailed", Outcome.INVALID_FORMULA),
        # Guessing the gold label without logic that proves it
        (
            payload(premises=["Implies(p, q)", "q"], conclusion="p"),
            "entailed",
            Outcome.VERDICT_NOT_PROVEN,
        ),
        (payload(), "contradicted", Outcome.WRONG_VERDICT),
        # Vacuous logic
        (payload(premises=["p", "not p"]), "entailed", Outcome.DEGENERATE),
        (payload(conclusion="q or not q"), "entailed", Outcome.DEGENERATE),
        (payload(premises=["q"]), "entailed", Outcome.DEGENERATE),
    ],
)
def test_flawed_analyses_do_not_get_full_reward(data, gold, outcome):
    result = reward(data, gold)
    assert result.outcome is outcome
    assert result.score < 0.5


def test_quotes_must_come_from_transcript():
    data = payload()
    data["premises"][0]["quote"] = "Taxes are theft."
    assert reward(data).outcome is Outcome.UNGROUNDED_QUOTE
    assert reward(data, transcript=None).outcome is Outcome.CORRECT


def test_invalid_gold_label_raises():
    with pytest.raises(ValueError):
        reward(payload(), gold="yes")


def test_thread_safe():
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: reward(payload()), range(100)))
    assert {r.outcome for r in results} == {Outcome.CORRECT}
