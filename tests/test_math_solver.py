import pytest

from math_solver import calculate_expected_answer, verify_math_answer


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("what is 2+2", 4),
        ("Calculate -8 * 3.", -24),
    ],
)
def test_calculates_expected_integer_arithmetic_answer(question, expected):
    assert calculate_expected_answer(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Solve for x: x + 6 = 96.", 90),
        ("x - 3 = 5", 8),
    ],
)
def test_calculates_expected_simple_linear_equation_answer(question, expected):
    assert calculate_expected_answer(question) == expected


def test_returns_none_for_unsupported_questions():
    assert calculate_expected_answer("What is a + a?") is None
    assert calculate_expected_answer("Tell me about addition") is None


def test_verifies_correct_generated_answer():
    assert verify_math_answer(
        "What is 2 + 2?", "Add the two numbers. Answer: 4"
    ) == "Verified correct: 4."


def test_reports_incorrect_generated_answer_without_replacing_it():
    assert verify_math_answer(
        "What is 2 + 2?", "Add the two numbers. Answer: 5"
    ) == "Incorrect: model answered 5; correct answer is 4."


def test_reports_unparseable_generated_answer():
    assert verify_math_answer("What is 2 + 2?", "gibberish") == (
        "Could not verify the generated answer; correct answer is 4."
    )
