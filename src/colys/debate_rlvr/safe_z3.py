"""Check untrusted, model-written formulas with Z3.

Formulas use a small Python-like language: ``and/or/not`` or
``And/Or/Not/Implies/Iff``, comparisons (chains allowed) and linear arithmetic.
They are parsed to a syntax tree and translated node by node through an
allowlist. Nothing is ever evaluated as Python.
"""

import ast
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

import z3

from .schema import MAX_FORMULA_CHARS, Sort, Verdict

MAX_DEPTH = 32
# Z3 work units per check, roughly 1s. Meant to trip before the timeout, because
# unlike wall time it does not depend on machine speed, keeping rewards repeatable.
DEFAULT_RLIMIT = 1_000_000
DEFAULT_TIMEOUT_MS = 10_000  # backstop, shared by all checks of one argument

# No quotes, brackets, newlines or non-ASCII (Python normalises Unicode names).
_ALLOWED_CHARS = re.compile(r"[A-Za-z0-9_ ()+\-*/<>=!,.]+")
# No exponents: 1e999999999 would build an enormous integer.
_NUMBER = re.compile(r"[0-9]{1,18}(\.[0-9]{1,18})?")


class FormulaError(ValueError):
    """The formula is malformed, ill-typed or outside the allowed language."""


class CheckStatus(StrEnum):
    OK = "ok"
    INCONSISTENT_PREMISES = "inconsistent_premises"  # would entail anything
    TRIVIAL_CONCLUSION = "trivial_conclusion"  # true or false regardless of premises
    CIRCULAR = "circular"  # one premise just restates or negates the conclusion
    UNKNOWN = "unknown"  # resource limit reached


@dataclass(frozen=True)
class CheckResult:
    status: CheckStatus
    verdict: Verdict | None = None


def check_argument(
    sorts: Mapping[str, Sort],
    premises: Sequence[str],
    conclusion: str,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    rlimit: int = DEFAULT_RLIMIT,
) -> CheckResult:
    """Decide how ``conclusion`` relates to ``premises``.

    Raises FormulaError if any formula is not acceptable.
    """
    checker = _Checker(sorts, timeout_ms, rlimit)
    ps = [checker.compile(p) for p in premises]
    c = checker.compile(conclusion)
    not_c = z3.Not(c)
    sat = checker.sat

    try:
        if not sat(*ps):
            return CheckResult(CheckStatus.INCONSISTENT_PREMISES)
        if not sat(c) or not sat(not_c):
            return CheckResult(CheckStatus.TRIVIAL_CONCLUSION)
        if any(not sat(p != c) or not sat(p == c) for p in ps):
            return CheckResult(CheckStatus.CIRCULAR)
        if not sat(*ps, not_c):
            return CheckResult(CheckStatus.OK, Verdict.ENTAILED)
        if not sat(*ps, c):
            return CheckResult(CheckStatus.OK, Verdict.CONTRADICTED)
        return CheckResult(CheckStatus.OK, Verdict.UNDETERMINED)
    except (_Unknown, z3.Z3Exception):
        return CheckResult(CheckStatus.UNKNOWN)


def equivalent(
    sorts: Mapping[str, Sort],
    left: Sequence[str],
    right: Sequence[str],
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None:
    """Whether two non-empty lists of formulas, each taken jointly, mean the same.

    None if a resource limit was reached. Raises FormulaError like check_argument.
    """
    checker = _Checker(sorts, timeout_ms, rlimit)
    a, b = (z3.And([checker.compile(f) for f in side]) for side in (left, right))
    try:
        return not checker.sat(a != b)
    except (_Unknown, z3.Z3Exception):
        return None


class _Unknown(Exception):
    pass


class _Checker:
    """Compiles and solves formulas within one shared time budget."""

    def __init__(
        self, sorts: Mapping[str, Sort], timeout_ms: int, rlimit: int
    ) -> None:
        # Private context: Z3's global one is not thread-safe.
        self.ctx = z3.Context()
        make = {Sort.BOOL: z3.Bool, Sort.INT: z3.Int, Sort.REAL: z3.Real}
        self.env = {name: make[sort](name, self.ctx) for name, sort in sorts.items()}
        self.rlimit = rlimit
        self.deadline = time.monotonic() + timeout_ms / 1000

    def compile(self, source: str) -> z3.BoolRef:
        return _compile_formula(source, self.env, self.ctx)

    def sat(self, *formulas: z3.BoolRef) -> bool:
        remaining_ms = int((self.deadline - time.monotonic()) * 1000)
        if remaining_ms <= 0:
            raise _Unknown
        solver = z3.Solver(ctx=self.ctx)
        solver.set("timeout", remaining_ms)
        solver.set("rlimit", self.rlimit)
        solver.add(*formulas)
        result = solver.check()
        if result == z3.unknown:
            raise _Unknown
        return result == z3.sat


def _compile_formula(
    source: str, env: Mapping[str, z3.ExprRef], ctx: z3.Context
) -> z3.BoolRef:
    source = source.strip()
    if len(source) > MAX_FORMULA_CHARS:
        raise FormulaError("formula is too long")
    if not _ALLOWED_CHARS.fullmatch(source):
        raise FormulaError("formula is empty or contains a forbidden character")
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise FormulaError("formula is not valid syntax") from exc
    return _Compiler(source, env, ctx).boolean(tree.body, 0)


class _Compiler:
    def __init__(
        self, source: str, env: Mapping[str, z3.ExprRef], ctx: z3.Context
    ) -> None:
        self.source = source
        self.env = env
        self.ctx = ctx

    def boolean(self, node: ast.expr, depth: int) -> z3.BoolRef:
        expr = self.expr(node, depth)
        if not z3.is_bool(expr):
            raise FormulaError("expected a true/false expression, got a number")
        return expr

    def number(self, node: ast.expr, depth: int) -> z3.ArithRef:
        expr = self.expr(node, depth)
        if not z3.is_arith(expr):
            raise FormulaError("expected a number, got a true/false expression")
        return expr

    def expr(self, node: ast.expr, depth: int) -> z3.ExprRef:
        if depth > MAX_DEPTH:
            raise FormulaError("formula is nested too deeply")
        d = depth + 1
        match node:
            case ast.Name(id=name):
                if name not in self.env:
                    raise FormulaError(f"undeclared variable {name!r}")
                return self.env[name]
            case ast.Constant(value=bool() as value):
                return z3.BoolVal(value, self.ctx)
            case ast.Constant():
                value = self.literal(node)
                if value.denominator == 1:
                    return z3.IntVal(value.numerator, self.ctx)
                return z3.RealVal(value, self.ctx)
            case ast.BoolOp(op=op, values=values):
                args = [self.boolean(v, d) for v in values]
                return z3.And(args) if isinstance(op, ast.And) else z3.Or(args)
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return z3.Not(self.boolean(operand, d))
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return -self.number(operand, d)
            case ast.BinOp(left=left, op=op, right=right):
                return self.arithmetic(left, op, right, d)
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                operands = [self.expr(n, d) for n in (left, *comparators)]
                parts = [
                    self.compare(a, op, b)
                    for a, op, b in zip(operands, ops, operands[1:])
                ]
                return parts[0] if len(parts) == 1 else z3.And(parts)
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
                return self.call(name, [self.boolean(a, d) for a in args])
        raise FormulaError(f"{type(node).__name__} is not allowed")

    def literal(self, node: ast.Constant) -> Fraction:
        # Read the source text: going through float would lose precision.
        text = ast.get_source_segment(self.source, node) or ""
        if not _NUMBER.fullmatch(text):
            raise FormulaError("unsupported literal")
        return Fraction(text)

    def arithmetic(
        self, left: ast.expr, op: ast.operator, right: ast.expr, depth: int
    ) -> z3.ArithRef:
        a = self.number(left, depth)
        if isinstance(op, ast.Div):
            # Exact division. Z3 would otherwise truncate ints and let x/0 be anything.
            divisor = self.literal(right) if isinstance(right, ast.Constant) else 0
            if divisor == 0:
                raise FormulaError("can only divide by a non-zero number literal")
            return _to_real(a) * z3.RealVal(1 / divisor, self.ctx)
        a, b = _same_sort(a, self.number(right, depth))
        match op:
            case ast.Add():
                return a + b
            case ast.Sub():
                return a - b
            case ast.Mult():
                if _has_variable(left) and _has_variable(right):
                    raise FormulaError("cannot multiply two variables")
                return a * b
        raise FormulaError(f"{type(op).__name__} is not allowed")

    def compare(self, a: z3.ExprRef, op: ast.cmpop, b: z3.ExprRef) -> z3.BoolRef:
        if z3.is_bool(a) != z3.is_bool(b):
            raise FormulaError("cannot compare a number with a true/false expression")
        if z3.is_arith(a):
            a, b = _same_sort(a, b)
        elif not isinstance(op, (ast.Eq, ast.NotEq)):
            raise FormulaError("cannot order true/false expressions")
        match op:
            case ast.Eq():
                return a == b
            case ast.NotEq():
                return a != b
            case ast.Lt():
                return a < b
            case ast.LtE():
                return a <= b
            case ast.Gt():
                return a > b
            case ast.GtE():
                return a >= b
        raise FormulaError(f"{type(op).__name__} is not allowed")

    def call(self, name: str, args: list[z3.BoolRef]) -> z3.BoolRef:
        match name, args:
            case "And", [_, _, *_]:
                return z3.And(args)
            case "Or", [_, _, *_]:
                return z3.Or(args)
            case "Not", [a]:
                return z3.Not(a)
            case "Implies", [a, b]:
                return z3.Implies(a, b)
            case "Iff", [a, b]:
                return a == b
        raise FormulaError(f"unknown function or wrong argument count: {name!r}")


def _has_variable(node: ast.expr) -> bool:
    return any(isinstance(n, ast.Name) for n in ast.walk(node))


def _to_real(a: z3.ArithRef) -> z3.ArithRef:
    return z3.ToReal(a) if a.is_int() else a


def _same_sort(a: z3.ArithRef, b: z3.ArithRef) -> tuple[z3.ArithRef, z3.ArithRef]:
    if a.is_int() and b.is_int():
        return a, b
    return _to_real(a), _to_real(b)
