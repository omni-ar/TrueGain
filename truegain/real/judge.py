"""Runs one-line Python answers written by a model, without ever running free code.

Only a short list of syntax, functions and methods is allowed, so an answer cannot reach files, the network, or this
program. And every answer has a small fixed budget of work, so it cannot hang or fill the memory either.
"""

from __future__ import annotations

import ast
import builtins
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from types import CodeType
from typing import Any, ClassVar

BAD = object()  # what a broken or refused answer evaluates to


BUDGET = 5_000  # what one answer may spend on one input list; ordinary answers need a few hundred at most
LONGEST, LARGEST = 1_000, 10**15


class _TooMuch(Exception):
    pass


def _range(*args: int) -> range:
    r = range(*args)
    if len(r) > 50:
        raise _TooMuch
    return r


def _round(number: Any, ndigits: Any = None) -> Any:
    if isinstance(ndigits, int) and ndigits < -LONGEST:  # Python would first work out ten to that power
        raise _TooMuch
    return round(number, ndigits)


class _Meter:
    """Makes every call, loop step, comparison, slice and sum pay for the size of what it touches, before it runs.

    So the work is bounded for any answer, however it is nested, and the same answer always gets the same verdict.
    """

    def __init__(self) -> None:
        self.left = BUDGET

    def look(self, value: Any) -> Any:
        """Charges for everything inside a value and hands it on."""
        waiting = [value]
        while waiting:
            v = waiting.pop()
            self.left -= 1
            if isinstance(v, str):
                self.left -= len(v)
            elif isinstance(v, list | tuple | set | frozenset | dict):
                if len(v) > self.left:
                    raise _TooMuch
                waiting += v
                if isinstance(v, dict):
                    waiting += v.values()
            if self.left < 0:
                raise _TooMuch
        return value

    def call(self, f: Callable[..., Any], *args: Any, **named: Any) -> Any:
        self.look([getattr(f, "__self__", None), args, named])
        return f(*args, **named)

    def each(self, items: Iterable[Any]) -> Iterator[Any]:
        for item in items:
            self.look(None)
            yield item

    def plus(self, a: Any, b: Any) -> Any:
        self.look((a, b))
        return self.small(a + b)

    def times(self, a: Any, b: Any) -> Any:
        self.look((a, b))
        for items, n in ((a, b), (b, a)):
            if isinstance(items, str | list | tuple) and isinstance(n, int) and len(items) * n > LONGEST:
                raise _TooMuch
        return self.small(a * b)

    def mod(self, a: Any, b: Any) -> Any:
        if isinstance(a, str):  # "%999999999d" % 1 would fill the memory
            raise _TooMuch
        return a % b

    @staticmethod
    def small(value: Any) -> Any:
        if isinstance(value, int | float) and abs(value) > LARGEST:
            raise _TooMuch
        return value


class _Priced(ast.NodeTransformer):
    """Rewrites an allowed answer so that its work goes through a meter. Its own names cannot start with "_"."""

    PRICED: ClassVar = {ast.Add: "_plus", ast.Mult: "_times", ast.Mod: "_mod"}

    @staticmethod
    def through(name: str, *args: ast.expr) -> ast.Call:
        return ast.Call(ast.Name(name, ast.Load()), list(args), [])

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        return ast.Call(ast.Name("_call", ast.Load()), [node.func, *node.args], node.keywords)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        name = self.PRICED.get(type(node.op))
        return self.through(name, node.left, node.right) if name else node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        node.left = self.through("_look", node.left)
        node.comparators = [self.through("_look", c) for c in node.comparators]
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        node.value = self.through("_look", node.value)
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        self.generic_visit(node)
        node.iter = self.through("_each", node.iter)
        return node


_NAMES = """abs all any bool dict enumerate filter float int len list map max min reversed round set sorted str sum
tuple zip"""
FUNCTIONS: dict[str, Callable[..., Any]] = {k: getattr(builtins, k) for k in _NAMES.split()} | {
    "range": _range,
    "round": _round,
}
METHODS = frozenset(
    [
        "fromkeys",
        "count",
        "index",
        "get",
        "items",
        "keys",
        "values",
        "split",
        "join",
        "isdigit",
        "union",
        "intersection",
    ]
)
SYNTAX = (
    ast.Expression, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp, ast.comprehension, ast.Name, ast.Load,
    ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.IfExp, ast.Subscript, ast.Slice, ast.Call, ast.Attribute, ast.Lambda, ast.arguments, ast.arg, ast.Starred,
    ast.keyword, ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.FloorDiv, ast.Div, ast.USub, ast.UAdd, ast.Not, ast.And,
    ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)  # fmt: skip


def _allowed(node: ast.AST) -> bool:
    if not isinstance(node, SYNTAX):
        return False
    if isinstance(node, ast.Attribute):
        return node.attr in METHODS
    if isinstance(node, ast.Name):
        return not node.id.startswith("_")
    if isinstance(node, ast.arg):  # or a lambda could put something else in the place of the meter
        return not node.arg.startswith("_")
    if isinstance(node, ast.Constant):
        v = node.value
        small = isinstance(v, int | float) and abs(v) <= 100
        return v is None or small or (isinstance(v, str) and len(v) < 20)
    return True


def compile_answer(text: str) -> CodeType | None:
    """Compiles an answer, or returns None if it is not one allowed expression."""
    if len(text) > 200:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # odd but legal answers such as "x is not 3" would flood the log
        try:
            tree = ast.parse(text.strip(), mode="eval")
            if not all(map(_allowed, ast.walk(tree))):
                return None
            compile(tree, "answer", "eval")  # mistakes that only show here must be found before the rewrite
            return compile(ast.fix_missing_locations(_Priced().visit(tree)), "answer", "eval")
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None


def run(code: CodeType | None, xs: Sequence[int]) -> Any:
    """The answer's value for one input list, or BAD."""
    if code is None:
        return BAD
    m = _Meter()
    priced = {"_look": m.look, "_call": m.call, "_each": m.each, "_plus": m.plus, "_times": m.times, "_mod": m.mod}
    try:
        value = eval(code, {"__builtins__": {}, **FUNCTIONS, **priced, "xs": list(xs)})
        value = list(value) if isinstance(value, map | filter | zip | enumerate | reversed) else value
        return m.look(value)
    except Exception:  # a model can write anything, so any failure is simply a wrong answer
        return BAD
