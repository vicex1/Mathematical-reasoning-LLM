import re

from model import EOS, format_prompt


def render(record):
    return (
        f"{format_prompt(record['question'])} "
        f"{record['solution']} Answer: {record['answer']}{EOS}"
    )


def parse_answer(text):
    answer_section = text.rsplit("Answer:", 1)
    if len(answer_section) == 1:
        return None

    match = re.match(r"\s*(-?\d+)(?![\w.])", answer_section[1])
    return int(match.group(1)) if match else None
