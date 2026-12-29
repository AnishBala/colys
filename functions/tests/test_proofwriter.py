import json

import pytest

from colys.debate_rlvr.proofwriter import (
    Example,
    Skipped,
    SkipReason,
    convert_theory,
    format_agreement,
    load_proofwriter,
    measure_agreement,
    z3_outcome,
)
from colys.debate_rlvr.reward import Outcome, compute_reward
from colys.debate_rlvr.safe_z3 import CheckStatus
from colys.debate_rlvr.schema import Verdict


def lit(subject, relation, object_, sign="+"):
    return f'("{subject}" "{relation}" "{object_}" "{sign}")'


def rule(*conditions, result):
    return f"(({' '.join(conditions)}) -> {result})"


def theory(facts, rules, questions, **extra):
    """facts/rules: (sentence, representation); questions: (representation, answer)."""
    return {
        "id": "T1",
        "theory": " ".join(text for text, _ in facts + rules),
        "triples": {
            f"triple{i}": {"text": "reworded", "representation": r}
            for i, (_, r) in enumerate(facts, 1)
        },
        "rules": {
            f"rule{i}": {"text": "reworded", "representation": r}
            for i, (_, r) in enumerate(rules, 1)
        },
        "questions": {
            f"Q{i}": {"question": "?", "answer": a, "QDep": 1, "representation": r}
            for i, (r, a) in enumerate(questions, 1)
        },
    } | extra


BOB_RED = ("Bob is red.", lit("Bob", "is", "red"))
ANN_BIG = ("Ann is big.", lit("Ann", "is", "big"))
RED_KIND = (
    "Red people are kind.",
    rule(lit("someone", "is", "red"), result=lit("someone", "is", "kind")),
)


def convert(facts, rules, *questions):
    return list(convert_theory(theory(facts, rules, list(questions))))


def test_converts_question_with_only_related_logic():
    [example] = convert(
        [BOB_RED, ANN_BIG], [RED_KIND], (lit("Bob", "is", "kind"), True)
    )
    assert example.id == "T1/Q1"
    analysis = example.analysis
    assert [(p.quote, p.formula) for p in analysis.premises] == [
        ("Bob is red.", "bob_is_red"),
        ("Red people are kind.", "Implies(bob_is_red, bob_is_kind)"),
    ]
    assert analysis.conclusion.formula == "bob_is_kind"
    assert {v.name: v.meaning for v in analysis.variables} == {
        "bob_is_kind": "Bob is kind",
        "bob_is_red": "Bob is red",
    }
    assert analysis.verdict is Verdict.ENTAILED


def test_converted_example_earns_full_reward():
    [example] = convert([BOB_RED], [RED_KIND], (lit("Bob", "is", "kind", "-"), False))
    result = compute_reward(
        example.analysis.model_dump_json(), "contradicted", example.transcript
    )
    assert result.outcome is Outcome.CORRECT


def test_generic_rule_covers_every_entity_that_matters():
    likes = lit("someone", "likes", "Bob")
    rules = [("All who like Bob are liked by Ann.",
              rule(likes, result=lit("Ann", "likes", "someone")))]
    facts = [("Cy likes Bob.", lit("Cy", "likes", "Bob"))]
    [example] = convert(facts, rules, (lit("Ann", "likes", "Cy"), True))
    assert example.analysis.premises[1].formula == "Implies(cy_likes_bob, ann_likes_cy)"

    # Ann likes Bob links two instances of the rule: it is a result and a condition.
    [example] = convert(facts, rules, (lit("Ann", "likes", "Ann"), "Unknown"))
    assert example.analysis.premises[0].formula == (
        "And(Implies(ann_likes_bob, ann_likes_ann), "
        "Implies(bob_likes_bob, ann_likes_bob))"
    )


@pytest.mark.parametrize("sign", ["-", "~"])
def test_both_negation_signs_mean_not(sign):
    r = rule(lit("Bob", "is", "red"), lit("Bob", "is", "big", sign),
             result=lit("Bob", "is", "kind", "-"))
    [example] = convert([], [("Rule.", r)], (lit("Bob", "is", "kind"), "Unknown"))
    assert example.analysis.premises[0].formula == (
        "Implies(bob_is_red and not bob_is_big, not bob_is_kind)"
    )


def test_multiword_names():
    fact = ("It has it.", lit("circuit", "has", "light bulb"))
    [example] = convert([fact], [], (lit("circuit", "has", "light bulb"), True))
    assert example.analysis.conclusion.formula == "circuit_has_light_bulb"


def test_paraphrased_theories_quote_the_mapped_sentence():
    record = theory(
        [BOB_RED, ("", lit("Bob", "is", "big"))],
        [],
        [(lit("Bob", "is", "big"), True)],
        theory="Big Bob went red.",
        mappings={"triple1": "sent1", "triple2": "sent1"},
        sentences={"sent1": "Big Bob went red."},
    )
    [example] = convert_theory(record)
    assert [p.quote for p in example.analysis.premises] == ["Big Bob went red."]


def test_semicolon_in_mapped_sentence_is_a_full_stop_in_the_theory():
    record = theory(
        [BOB_RED],
        [],
        [(lit("Bob", "is", "red"), True)],
        theory="Bob ran.  He went red.",
        mappings={"triple1": "sent1"},
        sentences={"sent1": "Bob ran; He went red."},
    )
    [example] = convert_theory(record)
    quote = example.analysis.premises[0].quote
    assert quote == "Bob ran. He went red."
    result = compute_reward(
        example.analysis.model_dump_json(), "entailed", example.transcript
    )
    assert result.outcome is not Outcome.UNGROUNDED_QUOTE


def test_skip_reasons():
    def reason(facts, rules, question):
        [item] = convert(facts, rules, (question, "Unknown"))
        assert isinstance(item, Skipped)
        return item.reason

    def chain(n, conditions=1, noun="a"):
        return [
            (
                f"Rule {i}.",
                rule(
                    *(lit("Bob", "is", f"{noun}{i}x{j}") for j in range(conditions)),
                    result=lit("Bob", "is", "kind"),
                ),
            )
            for i in range(n)
        ]

    kind = lit("Bob", "is", "kind")
    assert reason([ANN_BIG], [], kind) is SkipReason.NO_RELATED_PREMISES
    assert reason([], chain(17), kind) is SkipReason.TOO_MANY_PREMISES
    assert reason([], chain(16, 2), kind) is SkipReason.TOO_MANY_VARIABLES
    assert reason([], chain(1, 5, "a" * 100), kind) is SkipReason.FORMULA_TOO_LONG
    assert isinstance(convert([], chain(16), (kind, "Unknown"))[0], Example)


@pytest.mark.parametrize(
    "change",
    [
        {"theory": "Bob is red. Extra sentence."},
        {"triples": {"triple1": {"representation": '("Bob" "is" "red")'}}},
    ],
)
def test_unexpected_data_raises(change):
    record = theory([BOB_RED], [], [(lit("Bob", "is", "red"), True)]) | change
    with pytest.raises(ValueError):
        list(convert_theory(record))


def test_agreement_report(tmp_path):
    record = theory(
        [BOB_RED, ("Ann is not kind.", lit("Ann", "is", "kind", "-"))],
        [RED_KIND],
        [
            (lit("Bob", "is", "kind"), True),
            (lit("Bob", "is", "red"), True),  # restates a premise
            # ProofWriter never reasons backwards: Ann is not kind, so not red
            (lit("Ann", "is", "red"), "Unknown"),
            (lit("Bob", "is", "tall"), "Unknown"),
        ],
    )
    path = tmp_path / "meta-dev.jsonl"
    path.write_text(json.dumps(record) + "\n\n", encoding="utf-8")

    items = list(load_proofwriter(path))
    assert [z3_outcome(i.analysis) for i in items if isinstance(i, Example)] == [
        Verdict.ENTAILED,
        CheckStatus.CIRCULAR,
        Verdict.CONTRADICTED,
    ]
    report = measure_agreement(path)
    assert (report.agreed, report.decided) == (1, 2)
    assert report.skipped == {SkipReason.NO_RELATED_PREMISES: 1}
    assert "agrees on 1 of 2 decided (50.00%)" in format_agreement(report)
    assert measure_agreement(path, limit=1).outcomes.total() == 1
