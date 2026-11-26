import re

from data_format import parse_answer

_ARITHMETIC = re.compile(
    r"^\s*(?:(?:what\s+is|calculate|compute)\s+)?"
    r"(?P<left>-?\d+)\s*(?P<operator>[+*×-])\s*"
    r"(?P<right>-?\d+)\s*[?!.]?\s*$",
    re.IGNORECASE,
)
_EQUATION = re.compile(
    r"^\s*(?:solve\s+for\s+x\s*:\s*)?"
    r"x\s*(?P<operator>[+-])\s*(?P<offset>\d+)\s*=\s*"
    r"(?P<result>-?\d+)\s*[?.]?\s*$",
    re.IGNORECASE,
)


def calculate_expected_answer(question):
    match = _ARITHMETIC.fullmatch(question)
    if match:
        left = int(match["left"])
        right = int(match["right"])
        operator = match["operator"]

        if operator == "+":
            return left + right
        if operator == "-":
            return left - right
        return left * right

    match = _EQUATION.fullmatch(question)
    if match:
        offset = int(match["offset"])
        result = int(match["result"])
        if match["operator"] == "+":
            return result - offset
        return result + offset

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
