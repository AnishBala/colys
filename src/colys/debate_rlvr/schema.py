"""Structured output the model must produce when analysing a debate argument."""

import keyword
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

MAX_FORMULA_CHARS = 500
MAX_VARIABLES = 32
MAX_PREMISES = 16

# Names with a built-in meaning in the formula language (see safe_z3).
RESERVED_NAMES = frozenset({"And", "Or", "Not", "Implies", "Iff"})

Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]
Formula = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_FORMULA_CHARS
    ),
]
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")]


class Sort(StrEnum):
    BOOL = "bool"
    INT = "int"
    REAL = "real"


class Verdict(StrEnum):
    """How the conclusion relates to the premises."""

    ENTAILED = "entailed"
    CONTRADICTED = "contradicted"
    UNDETERMINED = "undetermined"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Variable(_Model):
    name: Identifier
    sort: Sort
    meaning: Text


class Premise(_Model):
    speaker: Text
    quote: Text = Field(description="Verbatim span of the transcript")
    formula: Formula


class Conclusion(_Model):
    text: Text
    formula: Formula


class DebateAnalysis(_Model):
    """One argument from a debate, formalised.

    ``premises`` are those of a single argument, so they must be jointly
    consistent. They are not everything both sides said.

    Field order is the order models write in. ``variables`` follows the formulas
    so that a model lists what it used instead of guessing what it will need.
    """

    premises: list[Premise] = Field(min_length=1, max_length=MAX_PREMISES)
    conclusion: Conclusion
    variables: list[Variable] = Field(min_length=1, max_length=MAX_VARIABLES)
    verdict: Verdict

    @model_validator(mode="after")
    def _check_variable_names(self) -> Self:
        names = [v.name for v in self.variables]
        if len(names) != len(set(names)):
            raise ValueError("variable names must be unique")
        for name in names:
            if name in RESERVED_NAMES or keyword.iskeyword(name):
                raise ValueError(f"variable name {name!r} is reserved")
        return self
