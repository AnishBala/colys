import json

from test_proofwriter import lit, rule, theory

from colys.debate_rlvr.dataset import read_rows, sample_rows, write_rows
from colys.debate_rlvr.prompts import SYSTEM_PROMPT, build_messages
from colys.debate_rlvr.reward import Outcome, compute_reward
from colys.debate_rlvr.schema import DebateAnalysis, Verdict


def chain_theory(i):
    """Bob is red -> kind; Ann is not kind, which rules out red only by logic."""
    record = theory(
        [
            ("Bob is red.", lit("Bob", "is", "red")),
            ("Ann is not kind.", lit("Ann", "is", "kind", "-")),
        ],
        [
            ("Red people are kind.",
             rule(lit("someone", "is", "red"), result=lit("someone", "is", "kind"))),
            ("Red people are not sad.",
             rule(lit("someone", "is", "red"), result=lit("someone", "is", "sad", "-"))),
        ],
        [
            (lit("Bob", "is", "kind"), True),
            (lit("Bob", "is", "kind", "-"), False),
            (lit("Bob", "is", "sad"), False),
            (lit("Bob", "is", "sad", "-"), True),
            (lit("Ann", "is", "sad"), "Unknown"),
            (lit("Ann", "is", "sad", "-"), "Unknown"),
            (lit("Bob", "is", "red"), True),  # circular
            (lit("Ann", "is", "red"), "Unknown"),  # Z3 disagrees
        ],
    )
    return record | {"id": f"T{i}"}


def write_theories(tmp_path, n):
    path = tmp_path / "depth-1" / "meta-train.jsonl"
    path.parent.mkdir()
    path.write_text("\n".join(json.dumps(chain_theory(i)) for i in range(n)))
    return path


def test_sample_is_balanced_verified_and_one_per_theory(tmp_path):
    rows = sample_rows(write_theories(tmp_path, 40), per_stratum=2)
    assert len(rows) == 12
    assert len({r.id.split("/")[0] for r in rows}) == 12
    for verdict in Verdict:
        negated = [r.negated for r in rows if r.verdict == verdict]
        assert sorted(negated) == [False, False, True, True]
    for r in rows:
        result = compute_reward(r.completion, r.verdict, r.transcript)
        assert result.outcome is Outcome.CORRECT


def test_sampling_is_reproducible_and_round_trips(tmp_path):
    source = write_theories(tmp_path, 40)
    rows = sample_rows(source, per_stratum=1, seed=3)
    assert rows == sample_rows(source, per_stratum=1, seed=3)
    write_rows(tmp_path / "out" / "train.jsonl", rows)
    assert read_rows(tmp_path / "out" / "train.jsonl") == rows


def test_prompt_example_is_itself_a_correct_answer():
    def field(name):
        return SYSTEM_PROMPT.split(f"Example {name}: ")[1].split("\nExample")[0]

    result = compute_reward(field("reply"), "contradicted", field("transcript"))
    assert result.outcome is Outcome.CORRECT
    assert "Claim: c" in build_messages("t", "c")[1]["content"]


def test_prompt_example_uses_the_schema_field_order():
    reply = SYSTEM_PROMPT.split("Example reply: ")[1]
    assert list(json.loads(reply)) == list(DebateAnalysis.model_fields)
