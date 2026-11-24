from data_format import parse_answer, render
from generate_data import OPS, make_problem
from model import EOS, format_prompt


def test_render_uses_shared_prompt_for_every_operation():
    for op in OPS:
        record = make_problem(op)
        assert render(record).startswith(format_prompt(record["question"]))
        assert render(record) == (
            f"{format_prompt(record['question'])} {record['solution']} "
            f"Answer: {record['answer']}{EOS}"
        )


def test_parse_answer_uses_last_answer_marker():
    assert parse_answer("Reasoning. Answer: 3 Answer: -12\x04") == -12
    assert parse_answer("No answer here") is None
    assert parse_answer("Answer: not-a-number") is None
    assert parse_answer("Answer: 12.5") is None
