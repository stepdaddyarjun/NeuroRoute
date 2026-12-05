"""Safe calculator (decision 9): Python's ast module with a strict whitelist.

NEVER uses eval / exec / compile-to-code / subprocess. The expression is parsed into a syntax tree and only
these node types are evaluated by our own code:
  numbers (int/float, not bool/complex), + - * / // % **, unary + -, parentheses,
  calls to sqrt, log, exp, round, abs, min, max (positional args only), and the names pi, e.
Limits: expression length, tree size, |exponent|, and |result|. Anything else -> CalculatorError.

Flow in a plan: SMALL_LLM turns a word problem into {"expression": "..."} -> this tool computes it ->
SMALL_LLM writes the final sentence using the tool result.

P9 fast path: when the user typed a BARE expression ("(1250*1.08)-300", "What is 4500 / 12 + 7.5?"),
`bare_expression` finds it without any model, the calculator reads it from the plan directly (no extraction
call), and on success its answer is the template "<expression> = <result>" (no phrasing call).
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from typing import Any

from neuroroute.core.config import CalculatorSettings
from neuroroute.core.schemas import InputAnalysis, NodeStatus, PlanNode


class CalculatorError(ValueError):
    pass


_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": (math.sqrt, 1, 1), "log": (math.log, 1, 2), "exp": (math.exp, 1, 1),
          "round": (round, 1, 2), "abs": (abs, 1, 1), "min": (min, 2, 10), "max": (max, 2, 10)}
_NAMES = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str, settings: CalculatorSettings | None = None) -> float | int:
    cfg = settings or CalculatorSettings()
    if not isinstance(expression, str) or not expression.strip():
        raise CalculatorError("empty expression")
    expr = expression.strip()
    if len(expr) > cfg.max_expression_chars:
        raise CalculatorError(f"expression too long ({len(expr)} > {cfg.max_expression_chars} characters)")
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise CalculatorError("not a valid arithmetic expression") from None
    size = sum(1 for _ in ast.walk(tree))
    if size > cfg.max_nodes:
        raise CalculatorError(f"expression too complex ({size} > {cfg.max_nodes} parts)")

    def check(value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalculatorError("result is not a real number")
        if isinstance(value, float) and not math.isfinite(value):
            raise CalculatorError("result is not finite")
        if abs(value) > cfg.max_abs_result:
            raise CalculatorError(f"result too large (> {cfg.max_abs_result:g})")
        return value

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise CalculatorError(f"constant {node.value!r} is not allowed")
            return check(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > cfg.max_exponent:
                raise CalculatorError(f"exponent {right} too large (max {cfg.max_exponent})")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise CalculatorError("division by zero")
            try:
                return check(_BIN[type(node.op)](left, right))
            except OverflowError:
                raise CalculatorError("result too large") from None
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return check(_UNARY[type(node.op)](ev(node.operand)))
        if isinstance(node, ast.Name):
            if node.id in _NAMES:
                return _NAMES[node.id]
            raise CalculatorError(f"name {node.id!r} is not allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise CalculatorError("only sqrt, log, exp, round, abs, min, max may be called")
            if node.keywords:
                raise CalculatorError("keyword arguments are not allowed")
            fn, lo, hi = _FUNCS[node.func.id]
            if not lo <= len(node.args) <= hi:
                raise CalculatorError(f"{node.func.id} takes {lo}-{hi} arguments")
            args = [ev(a) for a in node.args]
            if node.func.id == "round" and len(args) == 2 and (not isinstance(args[1], int) or abs(args[1]) > 12):
                raise CalculatorError("round() digits must be a whole number up to 12")
            try:
                return check(fn(*args))
            except (ValueError, OverflowError) as exc:
                raise CalculatorError(f"{node.func.id}: {exc}") from None
        raise CalculatorError(f"{type(node).__name__} is not allowed")

    return ev(tree)


# ---------------------------------------------------------------- P9 fast path: bare expressions

_BARE_PREFIX = re.compile(r"^\s*(?:what\s+is|calculate)\b\s*", re.IGNORECASE)
_BARE_FUNC = re.compile(r"\b(?:" + "|".join(_FUNCS) + r")\s*(?=\()")
_BARE_CHARS = re.compile(r"[\d\s.+\-*/%()]+")
_BARE_CHARS_FUNC = re.compile(r"[\d\s.,+\-*/%()]+")    # commas only as function-argument separators
_BARE_OPERATOR = re.compile(r"[+\-*/%]")
BARE_MAX_CHARS = 200


def bare_expression(text: str | None) -> str | None:
    """The expression, if the input is ONLY arithmetic after stripping a leading "what is" / "calculate" and
    every "=" and "?". Only numbers, + - * / // % **, parentheses and the calculator's functions (sqrt, log,
    exp, round, abs, min, max) may remain, with at least one operator or function. Anything else (a word, a
    unit, "x", "^", a thousands comma like 1,200, "17%") -> None: the normal LLM extraction path is used."""
    if not text:
        return None
    t = _BARE_PREFIX.sub("", text, count=1).replace("=", " ").replace("?", " ").strip()
    if not t or len(t) > BARE_MAX_CHARS:
        return None
    has_func = bool(_BARE_FUNC.search(t))
    rest = _BARE_FUNC.sub("", t)
    if not (_BARE_CHARS_FUNC if has_func else _BARE_CHARS).fullmatch(rest) or not re.search(r"\d", rest):
        return None
    if not has_func and not _BARE_OPERATOR.search(rest.strip().lstrip("+-")):
        return None                       # a lone number ("42", "-5") is not a computation
    try:
        ast.parse(t, mode="eval")         # syntax check only; evaluation happens in the calculator node
    except SyntaxError:
        return None
    return " ".join(t.split())


def template_answer(expression: str, result: str) -> str:
    return f"{expression} = {result}"


def format_number(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


_JSON_OBJ = re.compile(r"\{.*?\}", re.DOTALL)


def parse_expression(llm_text: str) -> str:
    """Pull {"expression": "..."} out of a model reply (tolerates code fences / extra words)."""
    if not llm_text:
        raise CalculatorError("model returned no expression")
    for candidate in [llm_text.strip(), *_JSON_OBJ.findall(llm_text)]:
        try:
            data = json.loads(candidate.strip().strip("`").removeprefix("json").strip())
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("expression"), str):
            return data["expression"]
    raise CalculatorError('model reply did not contain {"expression": "..."}')


def make_component(settings: CalculatorSettings):
    """Executor component: reads the expression node's text, computes it, never raises."""
    def calculator(node: PlanNode, analysis: InputAnalysis, outputs: dict):
        from neuroroute.execution.executor import NodeOutput   # local import: avoids an import cycle
        try:
            if node.params.get("expression") is not None:          # P9 fast path: literal, no LLM extraction
                expression = node.params["expression"]
            else:
                expression = parse_expression(outputs[node.params["expression_from"]].text or "")
            value = safe_eval(expression, settings)
        except CalculatorError as exc:
            return NodeOutput(status=NodeStatus.failed, data={"error": f"calculator: {exc}",
                                                               "reason": "calculator rejected the expression"})
        result = format_number(value)
        data = {"expression": expression, "result": result, "reason": f"{expression} = {result}"}
        if node.params.get("answer_template"):
            # P9 fast path: the calculator's output IS the final answer (no phrasing call)
            data["reason"] += " (template answer, no LLM phrasing call)"
            return NodeOutput(status=NodeStatus.executed, text=template_answer(expression, result), data=data)
        return NodeOutput(status=NodeStatus.executed, text=result, data=data)
    return calculator
