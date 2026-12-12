"""Restricted Python score functions, parsed as data and interpreted by closures.

The only inputs are named numeric features f and integer knobs x. Numeric
assignments, if/else, comparisons, and/or/not, ternaries, min/max and + - * /
are supported. Arithmetic saturates at ±1e6 and division by zero returns zero.
Every path must return a number. No user-defined functions or object access.
"""

import ast
import operator
from collections.abc import Callable

DEFAULT_SOURCE = 'def score(f, x):\n    return f["fit"] + 0.3 * f["rarity"]\n'
_LIMIT = 1e6
_ARITH = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / b if b else 0.0,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _bounded_text(text):
    if (
        type(text) is not str
        or len(text) > 2048
        or len(text.encode()) > 2048
        or "\x00" in text
        or any(c in text for c in "\v\f\x1c\x1d\x1e\x85\u2028\u2029")
        or len(text.splitlines()) > 64
    ):
        raise ValueError("invalid policy text or size")


def edit_line(source: str, line: int, before: str, after: str) -> str:
    """Replace one exact physical line, including indentation but excluding EOL."""
    _bounded_text(source)
    for text in (before, after):
        _bounded_text(text)
        if text and text.splitlines() != [text]:
            raise ValueError("expected a single line")
    lines = source.splitlines(keepends=True)
    if type(line) is not int or not 1 <= line <= len(lines):
        raise ValueError("invalid line number")
    old = lines[line - 1]
    if old.rstrip("\r\n") != before:
        raise ValueError("stale line preimage")
    lines[line - 1] = after + old[len(before) :]
    result = "".join(lines)
    _bounded_text(result)
    return result


def _number(value):
    if type(value) not in (int, float) or not -_LIMIT <= value <= _LIMIT:
        raise ValueError("expected finite number in [-1e6, 1e6]")
    return float(value)


def compile_score(
    source: str, features: set[str], space: dict[str, list[int]]
) -> Callable[[dict[str, float], dict[str, int]], float]:
    """Check every branch statically. Only construct closures for known operations."""
    _bounded_text(source)
    if not isinstance(features, (set, frozenset)) or type(space) is not dict:
        raise ValueError("expected feature names and a knob dictionary")
    try:
        tree = ast.parse(source, type_comments=True)
    except (SyntaxError, RecursionError, OverflowError) as exc:
        raise ValueError("bad score syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > 160:
        raise ValueError("too many policy nodes")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected a single score function")
    fn = tree.body[0]
    args = fn.args
    if (
        fn.name != "score"
        or fn.decorator_list
        or fn.returns
        or fn.type_comment
        or getattr(fn, "type_params", None)
        or args.defaults
        or args.kwonlyargs
        or args.posonlyargs
        or args.vararg
        or args.kwarg
        or [a.arg for a in args.args] != ["f", "x"]
        or any(a.annotation or a.type_comment for a in args.args)
    ):
        raise ValueError("expected exactly def score(f, x)")
    required = {"f": set(), "x": set()}

    def condition(node, names):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            left = expression(node.left, names)
            right = expression(node.comparators[0], names)
            compare = _COMPARE[type(node.ops[0])]
            return lambda env: compare(left(env), right(env))
        if isinstance(node, ast.BoolOp):
            terms = [condition(v, names) for v in node.values]
            combine = all if isinstance(node.op, ast.And) else any
            return lambda env: combine(t(env) for t in terms)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            test = condition(node.operand, names)
            return lambda env: not test(env)
        raise ValueError("expected comparison in condition")

    def expression(node, names):
        if isinstance(node, ast.Constant):
            val = _number(node.value)
            return lambda env: val
        if isinstance(node, ast.Name) and node.id in names:
            return lambda env: env[node.id]
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is str
        ):
            obj, key = node.value.id, node.slice.value
            if obj not in required or key not in (features if obj == "f" else space):
                raise ValueError("unknown policy input")
            required[obj].add(key)
            return lambda env: env[obj][key]
        if isinstance(node, ast.IfExp):
            test = condition(node.test, names)
            yes = expression(node.body, names)
            no = expression(node.orelse, names)
            return lambda env: yes(env) if test(env) else no(env)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = expression(node.operand, names)
            return operand if isinstance(node.op, ast.UAdd) else lambda env: -operand(env)
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH:
            left = expression(node.left, names)
            right = expression(node.right, names)
            operation = _ARITH[type(node.op)]
            return lambda env: max(-_LIMIT, min(_LIMIT, operation(left(env), right(env))))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("min", "max")
            and not node.keywords
            and 2 <= len(node.args) <= 8
        ):
            values = [expression(arg, names) for arg in node.args]
            select = min if node.func.id == "min" else max
            return lambda env: select(v(env) for v in values)
        raise ValueError("unsupported expression or undefined local")

    def statement(node, names):
        # None as the set of successor names means the path always returns.
        if isinstance(node, ast.Return):
            return expression(node.value, names), None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and not node.type_comment
        ):
            key = node.targets[0].id
            if key in ("f", "x", "min", "max", "score", "__debug__"):
                raise ValueError("reserved name")
            value = expression(node.value, names)
            return lambda env: env.__setitem__(key, value(env)), names | {key}
        if isinstance(node, ast.If):
            test = condition(node.test, names)
            yes, a = block(node.body, names)
            no, b = block(node.orelse, names)
            live = b if a is None else a if b is None else a & b
            return lambda env: yes(env) if test(env) else no(env), live
        raise ValueError("unsupported statement")

    def block(body, names):
        steps = []
        for node in body:
            if names is None:
                raise ValueError("unreachable policy statement")
            step, names = statement(node, names)
            steps.append(step)

        def run(env):
            for step in steps:
                value = step(env)
                if value is not None:
                    return value
            return None

        return run, names

    run, fallthrough = block(fn.body, set())
    if fallthrough is not None:
        raise ValueError("all paths must return a score")
    knobs = {}
    for key in required["x"]:
        domain = space[key]
        if (
            not isinstance(domain, list)
            or not domain
            or any(type(value) is not int or not -_LIMIT <= value <= _LIMIT for value in domain)
        ):
            raise ValueError("invalid knob domain")
        knobs[key] = frozenset(domain)

    def score(f, x):
        if type(f) is not dict or type(x) is not dict:
            raise ValueError("expected plain input dictionaries")
        numeric = {k: _number(f.get(k)) for k in required["f"]}
        config = {}
        for k, allowed in knobs.items():
            v = x.get(k)
            if type(v) is not int or v not in allowed:
                raise ValueError("invalid policy knob")
            config[k] = _number(v)
        return run({"f": numeric, "x": config})

    return score
