import json

import pytest

from colys.debate_rlvr.dataset import Row
from colys.debate_rlvr.evaluate import score, summarise
from colys.debate_rlvr.safe_z3 import equivalent
from colys.debate_rlvr.schema import Sort

TRANSCRIPT = "Bob is red. Red people are kind."


def completion(premises=("r", "Implies(r, k)"), conclusion="k", verdict="entailed"):
    quotes = ["Bob is red.", "Red people are kind."]
    return json.dumps(
        {
            "variables": [
                {"name": n, "sort": "bool", "meaning": n} for n in ("r", "k", "z")
            ],
            "premises": [
                {"speaker": "theory", "quote": q, "formula": f}
                for q, f in zip(quotes, premises)
            ],
            "conclusion": {"text": "Bob is kind.", "formula": conclusion},
            "verdict": verdict,
        }
    )


ROW = Row("T/Q1", "depth-1", 1, False, "entailed", TRANSCRIPT, "Bob is kind.",
          completion())


def test_reference_scores_full_marks():
    s = score(completion(), ROW)
    assert (s.reward, s.verdict_right, s.faithful) == (1.0, True, True)


def test_faithful_ignores_wording_of_the_logic():
    assert score(completion(premises=("r", "not r or k")), ROW).faithful


def test_rewarded_but_unfaithful_logic_is_detected():
    s = score(completion(premises=("z", "Implies(z, k)")), ROW)
    assert s.reward == 1.0
    assert not s.faithful


@pytest.mark.parametrize("text", ["", "not json", completion(premises=("r.x", "k"))])
def test_bad_completions_are_scored_not_raised(text):
    s = score(text, ROW)
    assert (s.reward, s.faithful) == (0.0, False)


def test_summary():
    s = summarise([score(completion(), ROW), score("", ROW)])
    assert (s["n"], s["reward"], s["correct"], s["faithful"]) == (2, 0.5, 0.5, 0.5)


def test_equivalent():
    sorts = {"p": Sort.BOOL, "q": Sort.BOOL}
    assert equivalent(sorts, ["Implies(p, q)"], ["Implies(not q, not p)"]) is True
    assert equivalent(sorts, ["p", "q"], ["p"]) is False
    assert equivalent(sorts, ["p"], ["q"], timeout_ms=0) is None
