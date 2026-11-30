import re

from math_ast import (
    Add,
    Divide,
    Equality,
    Group,
    MathSyntaxError,
    Multiply,
    Negate,
    Number,
    Power,
    SquareRoot,
    Subtract,
    Variable,
    evaluate,
    parse,
)
from data_format import parse_answer

_QUESTION_PREFIX = re.compile(
    r"^\s*(?:(?:what\s+is|calculate|compute)\s+)?", re.IGNORECASE
)
_SOLVE_PREFIX = re.compile(r"^\s*solve\s+for\s+x\s*:\s*", re.IGNORECASE)


def _linear_form(expression):
    if isinstance(expression, Number):
        return 0, expression.value
    if isinstance(expression, Variable):
        return (1, 0) if expression.name == "x" else None
    if isinstance(expression, Group):
        return _linear_form(expression.expression)
    if isinstance(expression, Negate):
        form = _linear_form(expression.operand)
        return (-form[0], -form[1]) if form is not None else None
    if isinstance(expression, (Add, Subtract)):
        left = _linear_form(expression.left)
        right = _linear_form(expression.right)
        if left is None or right is None:
            return None
        sign = -1 if isinstance(expression, Subtract) else 1
        return left[0] + sign * right[0], left[1] + sign * right[1]
    if isinstance(expression, Multiply):
        left = _linear_form(expression.left)
        right = _linear_form(expression.right)
        if left is None or right is None or left[0] and right[0]:
            return None
        return (
            left[0] * right[1] + right[0] * left[1],
            left[1] * right[1],
        )
    if isinstance(expression, Divide):
        numerator = _linear_form(expression.numerator)
        denominator = _linear_form(expression.denominator)
        if (
            numerator is None
            or denominator is None
            or denominator[0] != 0
            or denominator[1] == 0
        ):
            return None
        return (
            numerator[0] / denominator[1],
            numerator[1] / denominator[1],
        )
    if isinstance(expression, Power):
        try:
            exponent = evaluate(expression.exponent)
        except ValueError:
            return None
        if exponent == 1:
            return _linear_form(expression.base)
        if exponent == 0:
            base = _linear_form(expression.base)
            if base is not None and base[0] == 0 and base[1] != 0:
                return 0, 1
            return None
        base = _linear_form(expression.base)
        if base is not None and base[0] == 0:
            try:
                return 0, evaluate(expression)
            except ValueError:
                return None
        return None
    if isinstance(expression, SquareRoot):
        radicand = _linear_form(expression.radicand)
        if radicand is not None and radicand[0] == 0:
            try:
                return 0, evaluate(expression)
            except ValueError:
                return None
    return None


def _integer_result(value):
    return value.numerator if value.denominator == 1 else None


def calculate_expected_answer(question):
    if not isinstance(question, str):
        return None
    source = question.strip()
    solve_match = _SOLVE_PREFIX.match(source)
    if solve_match:
        source = source[solve_match.end():]
    else:
        source = _QUESTION_PREFIX.sub("", source, count=1)
    source = source.rstrip("?.!").strip().replace("×", "*")
    try:
        expression = parse(source)
    except MathSyntaxError:
        return None

    if isinstance(expression, Equality):
        left = _linear_form(expression.left)
        right = _linear_form(expression.right)
        if left is None or right is None:
            return None
        coefficient = left[0] - right[0]
        if coefficient == 0:
            return None
        return _integer_result((right[1] - left[1]) / coefficient)
    try:
        return _integer_result(evaluate(expression))
    except ValueError:
        return None


def verify_math_answer(question, generated_answer):
    expected = calculate_expected_answer(question)
    if expected is None:
        return None

    actual = parse_answer(generated_answer)
    if actual is None:
        return f"Could not verify the generated answer; correct answer is {expected}."
    if actual == expected:
        return f"Verified correct: {actual}."
    return f"Incorrect: model answered {actual}; correct answer is {expected}."
