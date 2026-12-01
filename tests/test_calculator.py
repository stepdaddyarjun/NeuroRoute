import ast
import inspect
import math

import pytest

import neuroroute.components.calculator as calc_module
from neuroroute.components.calculator import (CalculatorError, format_number, make_component, parse_expression,
                                              safe_eval)
from neuroroute.core.config import CalculatorSettings
from neuroroute.core.schemas import InputAnalysis, Modality, NodeStatus, NodeType, PlanNode
from neuroroute.execution.executor import NodeOutput


@pytest.mark.parametrize("expr,expected", [
    ("3 * 4.5", 13.5),
    ("20 - 3*4.50", 6.5),
    ("(12.5 + 7.5) / 4", 5),
    ("17 // 5", 3), ("17 % 5", 2), ("2 ** 10", 1024), ("2^10", 1024),
    ("-3 + +5", 2),
    ("sqrt(16) + abs(-2)", 6),
    ("round(2.345, 2)", 2.35), ("min(3, 9, 4)", 3), ("max(3, 9, 4)", 9),
    ("log(e)", 1), ("exp(0)", 1), ("pi", math.pi),
    ("5000 * (1 + 0.04/12) ** 36", 5000 * (1 + 0.04 / 12) ** 36),   # compound interest
])
def test_valid_expressions(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


MALICIOUS = [
    "__import__('os').system('dir')",
    "__import__('subprocess').run(['calc'])",
    "(1).__class__",
    "().__class__.__bases__[0].__subclasses__()",
    "math.sqrt(4)",                       # attribute access on a module
    "lambda: 1",
    "(lambda x: x)(1)",
    "9 ** 9999",
    "2 ** 10 ** 10",
    "10 ** 100",                          # exponent allowed, result too large
    "1" * 500,                            # very long input
    "+".join(["1"] * 150),                # long input
    "eval('1+1')", "exec('x=1')", "open('secrets.txt')", "compile('1','x','eval')",
    "[x for x in range(10)]",
    "{'a': 1}", "[1, 2, 3]", "(1, 2)",
    "'a' * 3", "b'abc'", "f'{1+1}'",
    "True + 1", "None", "1j * 2",
    "x + 1", "(y := 5)",
    "max(*[1, 2])", "round(1.5, ndigits=1)",
    "1 if 1 else 2", "1 < 2", "not 1", "1 and 2", "~1", "1 << 70",
    "sqrt(-1)", "log(0)", "exp(1000)", "1/0", "5 % 0",
    "", "   ", "import os",
]


@pytest.mark.parametrize("expr", MALICIOUS)
def test_malicious_and_invalid_inputs_are_rejected(expr):
    with pytest.raises(CalculatorError):
        safe_eval(expr)


def test_limits_are_configurable():
    tight = CalculatorSettings(max_expression_chars=10, max_exponent=3, max_abs_result=100, max_nodes=60)
    with pytest.raises(CalculatorError):
        safe_eval("2 ** 4", tight)
    with pytest.raises(CalculatorError):
        safe_eval("1+1+1+1+1+1", tight)       # 11 chars
    with pytest.raises(CalculatorError):
        safe_eval("99 * 99", tight)           # result > 100


def test_module_never_uses_eval_exec_or_subprocess():
    tree = ast.parse(inspect.getsource(calc_module))
    banned_calls = {"eval", "exec", "compile", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in banned_calls
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(n in ("subprocess", "os") for n in names)


@pytest.mark.parametrize("reply", [
    '{"expression": "3 * 4.5"}',
    '```json\n{"expression": "3 * 4.5"}\n```',
    'Sure! Here it is: {"expression": "3 * 4.5"} hope that helps',
    '[MOCK] {"expression": "3 * 4.5"}',
])
def test_parse_expression(reply):
    assert parse_expression(reply) == "3 * 4.5"


@pytest.mark.parametrize("reply", ["", "the answer is 13.5", '{"expr": "1+1"}', '{"expression": 5}'])
def test_parse_expression_rejects(reply):
    with pytest.raises(CalculatorError):
        parse_expression(reply)


def test_format_number():
    assert format_number(6.5) == "6.5" and format_number(14.0) == "14" and format_number(1024) == "1024"
    assert format_number(5636.359373) == "5636.359373"


def _analysis():
    return InputAnalysis(text="q", modalities=[Modality.text], word_count=1, sub_question_count=1)


def test_component_success_and_failure():
    comp = make_component(CalculatorSettings())
    node = PlanNode(id="n2", type=NodeType.calculator, depends_on=["n1"], params={"expression_from": "n1"})
    ok = comp(node, _analysis(), {"n1": NodeOutput(status=NodeStatus.executed, text='{"expression": "17*23+5"}')})
    assert ok.status == NodeStatus.executed and ok.text == "396" and ok.data["expression"] == "17*23+5"
    bad = comp(node, _analysis(), {"n1": NodeOutput(status=NodeStatus.executed,
                                                    text='{"expression": "__import__(\'os\')"}')})
    assert bad.status == NodeStatus.failed and "calculator:" in bad.data["error"]
