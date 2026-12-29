"""Load ProofWriter (open-world) questions as DebateAnalysis records.

Each question becomes one record whose verdict is ProofWriter's label. Run as a
script to measure how often Z3 agrees with those labels:

    uv run python -m colys.debate_rlvr.proofwriter FILE.jsonl [FILE.jsonl ...]

Rules about "someone"/"something" are expanded over every entity the theory
names. Only the expanded facts and rules connected to the question, directly or
through shared atoms, are kept: the others cannot affect the answer unless they
contradict each other.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any, NamedTuple

from .safe_z3 import CheckStatus, check_argument
from .schema import (
    MAX_FORMULA_CHARS,
    MAX_PREMISES,
    MAX_VARIABLES,
    Conclusion,
    DebateAnalysis,
    Premise,
    Sort,
    Variable,
    Verdict,
)

GENERIC = frozenset({"someone", "something"})
SPEAKER = "theory"  # ProofWriter has no speakers, but the schema needs one

_LITERAL = re.compile(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)')
_SHAPE = re.compile(r"L|\(\(L( L)*\) -> L\)")
_VERDICTS = {
    "True": Verdict.ENTAILED,
    "False": Verdict.CONTRADICTED,
    "Unknown": Verdict.UNDETERMINED,
}


class SkipReason(StrEnum):
    """Why a question cannot be expressed in the schema."""

    NO_RELATED_PREMISES = "no_related_premises"
    TOO_MANY_PREMISES = "too_many_premises"
    TOO_MANY_VARIABLES = "too_many_variables"
    FORMULA_TOO_LONG = "formula_too_long"


@dataclass(frozen=True)
class Example:
    id: str
    depth: int  # reasoning steps ProofWriter needed
    transcript: str
    analysis: DebateAnalysis


@dataclass(frozen=True)
class Skipped:
    id: str
    label: Verdict
    reason: SkipReason


class Atom(NamedTuple):
    subject: str
    relation: str
    object: str


class Literal(NamedTuple):
    atom: Atom
    positive: bool


class Clause(NamedTuple):
    """``conditions`` together imply ``result``; a fact has no conditions."""

    conditions: tuple[Literal, ...]
    result: Literal

    @property
    def atoms(self) -> set[Atom]:
        return {lit.atom for lit in (*self.conditions, self.result)}


def load_proofwriter(path: Path) -> Iterator[Example | Skipped]:
    """Convert every question in an OWA ``meta-{train,dev,test}.jsonl`` file."""
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield from convert_theory(json.loads(line))


def convert_theory(record: dict[str, Any]) -> Iterator[Example | Skipped]:
    statements = record["triples"] | record["rules"]
    clauses = [_parse(s["representation"]) for s in statements.values()]
    quotes = _quotes(record, list(statements))
    questions = {
        key: (q, _parse(q["representation"]).result)
        for key, q in record["questions"].items()
    }
    entities = _entities(
        chain(
            chain.from_iterable(c.atoms for c in clauses),
            (literal.atom for _, literal in questions.values()),
        )
    )
    expanded = [
        (i, instance)
        for i, clause in enumerate(clauses)
        for instance in _expand(clause, entities)
    ]

    for key, (question, conclusion) in questions.items():
        id_ = f"{record['id']}/{key}"
        label = _VERDICTS[str(question["answer"])]
        related, atoms = _related(expanded, conclusion.atom)
        names = _variable_names(atoms)
        formulas = {
            i: _formula(instances, names) for i, instances in sorted(related.items())
        }
        reason = _skip_reason(formulas, atoms)
        if reason:
            yield Skipped(id_, label, reason)
            continue
        yield Example(
            id=id_,
            depth=question["QDep"],
            transcript=record["theory"],
            analysis=DebateAnalysis(
                variables=[
                    Variable(name=name, sort=Sort.BOOL, meaning=" ".join(atom))
                    for atom, name in names.items()
                ],
                premises=[
                    Premise(speaker=SPEAKER, quote=quotes[i], formula=formula)
                    for i, formula in formulas.items()
                ],
                conclusion=Conclusion(
                    text=question["question"], formula=_literal(conclusion, names)
                ),
                verdict=label,
            ),
        )


def _parse(representation: str) -> Clause:
    if not _SHAPE.fullmatch(_LITERAL.sub("L", representation)):
        raise ValueError(f"unrecognised representation: {representation}")
    # "~" is negation as failure only in the closed-world files. Here it is "not".
    *conditions, result = (
        Literal(Atom(s, r, o), sign == "+")
        for s, r, o, sign in _LITERAL.findall(representation)
    )
    return Clause(tuple(conditions), result)


def _quotes(record: dict[str, Any], keys: list[str]) -> list[str]:
    """The theory sentence behind each statement.

    A statement's own ``text`` is sometimes a rewording, so it is not used.
    """
    theory = " ".join(record["theory"].split())
    if "mappings" in record:
        # Sentence pairs behind one statement are joined with ";" here, but are
        # separate sentences in the theory.
        sentences = {
            key: text if text in theory else text.replace(";", ".")
            for key, raw in record["sentences"].items()
            for text in [" ".join(raw.split())]
        }
        quotes = [sentences[record["mappings"][key]] for key in keys]
    else:
        quotes = re.split(r"(?<=\.) ", theory)
    if len(quotes) != len(keys) or any(q not in theory for q in quotes):
        raise ValueError(f"{record['id']}: cannot match statements to sentences")
    return quotes


def _entities(atoms: Iterable[Atom]) -> list[str]:
    found: set[str] = set()
    for atom in atoms:
        found.add(atom.subject)
        if atom.relation != "is":  # "is" takes an attribute, not an entity
            found.add(atom.object)
    return sorted(found - GENERIC)


def _expand(clause: Clause, entities: list[str]) -> list[Clause]:
    if not any(GENERIC & {a.subject, a.object} for a in clause.atoms):
        return [clause]

    def bind(literal: Literal, entity: str) -> Literal:
        subject, relation, object_ = literal.atom
        atom = Atom(
            entity if subject in GENERIC else subject,
            relation,
            entity if object_ in GENERIC else object_,
        )
        return Literal(atom, literal.positive)

    return [
        Clause(tuple(bind(c, e) for c in clause.conditions), bind(clause.result, e))
        for e in entities
    ]


def _related(
    expanded: list[tuple[int, Clause]], start: Atom
) -> tuple[dict[int, list[Clause]], list[Atom]]:
    """Clauses connected to ``start``, by statement index, and all their atoms."""
    atoms = {start}
    remaining = expanded
    while True:
        connected = [c for _, c in remaining if c.atoms & atoms]
        if not connected:
            break
        remaining = [(i, c) for i, c in remaining if not c.atoms & atoms]
        atoms.update(*(c.atoms for c in connected))
    related: dict[int, list[Clause]] = {}
    for i, clause in expanded:
        if clause.atoms & atoms:
            related.setdefault(i, []).append(clause)
    return related, sorted(atoms)


def _variable_names(atoms: list[Atom]) -> dict[Atom, str]:
    names = {a: re.sub(r"[^a-z0-9]+", "_", "_".join(a).lower()) for a in atoms}
    if len(set(names.values())) != len(names):
        raise ValueError(f"atoms share a variable name: {names}")
    return names


def _literal(literal: Literal, names: dict[Atom, str]) -> str:
    name = names[literal.atom]
    return name if literal.positive else f"not {name}"


def _formula(clauses: list[Clause], names: dict[Atom, str]) -> str:
    parts = []
    for clause in clauses:
        result = _literal(clause.result, names)
        if clause.conditions:
            conditions = " and ".join(_literal(c, names) for c in clause.conditions)
            result = f"Implies({conditions}, {result})"
        parts.append(result)
    return parts[0] if len(parts) == 1 else f"And({', '.join(parts)})"


def _skip_reason(formulas: dict[int, str], atoms: list[Atom]) -> SkipReason | None:
    if not formulas:
        return SkipReason.NO_RELATED_PREMISES
    if len(formulas) > MAX_PREMISES:
        return SkipReason.TOO_MANY_PREMISES
    if len(atoms) > MAX_VARIABLES:
        return SkipReason.TOO_MANY_VARIABLES
    if any(len(f) > MAX_FORMULA_CHARS for f in formulas.values()):
        return SkipReason.FORMULA_TOO_LONG
    return None


# --- Agreement report ---


@dataclass
class Agreement:
    """``outcomes`` counts (label, Z3 verdict or failure status) pairs."""

    outcomes: Counter[tuple[Verdict, Verdict | CheckStatus]]
    skipped: Counter[SkipReason]

    @property
    def decided(self) -> int:
        """Questions for which Z3 reached a verdict."""
        return sum(n for (_, z3), n in self.outcomes.items() if isinstance(z3, Verdict))

    @property
    def agreed(self) -> int:
        return sum(n for (label, z3), n in self.outcomes.items() if label == z3)


def z3_outcome(analysis: DebateAnalysis) -> Verdict | CheckStatus:
    result = check_argument(
        {v.name: v.sort for v in analysis.variables},
        [p.formula for p in analysis.premises],
        analysis.conclusion.formula,
    )
    return result.verdict or result.status


def measure_agreement(path: Path, limit: int | None = None) -> Agreement:
    """Compare Z3 with the labels, on the first ``limit`` questions if given."""
    report = Agreement(Counter(), Counter())
    for n, item in enumerate(load_proofwriter(path)):
        if n == limit:
            break
        if isinstance(item, Skipped):
            report.skipped[item.reason] += 1
        else:
            report.outcomes[item.analysis.verdict, z3_outcome(item.analysis)] += 1
    return report


def format_agreement(report: Agreement) -> str:
    converted, skipped = report.outcomes.total(), report.skipped.total()
    rate = f"{report.agreed / report.decided:.2%}" if report.decided else "n/a"
    lines = [
        f"questions {converted + skipped}, converted {converted}, skipped {skipped}",
        *(f"  skipped: {reason} {n}" for reason, n in report.skipped.most_common()),
        f"Z3 agrees on {report.agreed} of {report.decided} decided ({rate})",
    ]
    for (label, z3), n in sorted(report.outcomes.items()):
        lines.append(f"  label {label:<13} z3 {z3:<22} {n}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Report Z3 agreement with ProofWriter")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, help="questions per file")
    args = parser.parse_args()

    total = Agreement(Counter(), Counter())
    with ProcessPoolExecutor() as pool:
        reports = pool.map(partial(measure_agreement, limit=args.limit), args.files)
        for path, report in zip(args.files, reports):
            print(f"== {path}\n{format_agreement(report)}\n", flush=True)
            total.outcomes += report.outcomes
            total.skipped += report.skipped
    if len(args.files) > 1:
        print(f"== TOTAL\n{format_agreement(total)}")


if __name__ == "__main__":
    main()
