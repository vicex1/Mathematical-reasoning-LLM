import re

from data_format import parse_answer, render
from generate_data import OPS, make_problem
from model import EOS, format_prompt


def independently_compute(question):
    match = re.fullmatch(r"What is (\d+) ([+*-]) (\d+)\?", question)
    if match:
        left, operator, right = match.groups()
        return {"+": int(left) + int(right),
                "-": int(left) - int(right),
                "*": int(left) * int(right)}[operator]
    match = re.fullmatch(r"Solve for x: x \+ (\d+) = (\d+)\.", question)
    assert match
    return int(match[2]) - int(match[1])


def test_render_uses_shared_prompt_for_every_operation():
    for op in OPS:
        record = make_problem(op)
        assert render(record).startswith(format_prompt(record["question"]))
        assert render(record).endswith(f"Answer: {record['answer']}{EOS}")


def test_parse_answer_uses_last_answer_marker():
    assert parse_answer("Reasoning. Answer: 3 Answer: -12\x04") == -12
    assert parse_answer("No answer here") is None
    assert parse_answer("Answer: not-a-number") is None
    assert parse_answer("Answer: 12.5") is None


def test_all_formats_keep_answers_parseable_and_verified():
    for op in OPS:
        record = make_problem(op)
        expected = independently_compute(record["question"])
        for format_name in ("plain", "reversed", "scratchpad"):
            rendered = render(record, format_name)
            assert parse_answer(rendered) == expected
            assert expected == record["answer"]
    reversed_record = make_problem("add")
    assert "Answer (reversed):" in render(reversed_record, "reversed")
    assert "Column work:" in render(reversed_record, "scratchpad")
