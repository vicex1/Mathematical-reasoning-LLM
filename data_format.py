import re

from model import EOS, format_prompt


def canonical_question(question):
    if question is None:
        return None
    canonical = re.sub(r"\s+", " ", question.strip())
    for operator in ("+", "*"):
        match = re.fullmatch(rf"What is (\d+) \{operator} (\d+)\?", canonical)
        if match:
            left, right = sorted((int(match[1]), int(match[2])))
            return f"What is {left} {operator} {right}?"
    return canonical


def _plain_solution(record):
    question = record["question"]
    if " + " in question and question.startswith("What is"):
        return "Add the two numbers."
    if " - " in question and question.startswith("What is"):
        return "Subtract the second number."
    if " * " in question:
        return "Multiply the numbers."
    match = re.search(r"x \+ (\d+) =", question)
    if match:
        return f"Subtract {match[1]} from both sides."
    return record["solution"]


def _column_solution(record):
    question = record["question"]
    match = re.fullmatch(r"What is (\d+) ([+*-]) (\d+)\?", question)
    if match:
        left, operator, right = match.groups()
        if operator == "+":
            carry = 0
            work = []
            names = ("ones", "tens", "hundreds", "thousands", "ten-thousands")
            for index, (a, b) in enumerate(zip(
                left[::-1].ljust(max(len(left), len(right)), "0"),
                right[::-1].ljust(max(len(left), len(right)), "0"),
            )):
                total = int(a) + int(b) + carry
                work.append(
                    f"{names[index]} {a}+{b}+{carry}={total}, "
                    f"write {total % 10}, carry {total // 10}"
                )
                carry = total // 10
            if carry:
                work.append(f"final carry {carry}")
            return "Column work: " + "; ".join(work) + "."
        if operator == "*":
            multiplier = int(right)
            carry = 0
            work = []
            names = ("ones", "tens", "hundreds", "thousands", "ten-thousands")
            for index, digit in enumerate(left[::-1]):
                product = int(digit) * multiplier + carry
                work.append(
                    f"{names[index]} {digit}*{multiplier}+{carry}={product}, "
                    f"write {product % 10}, carry {product // 10}"
                )
                carry = product // 10
            if carry:
                work.append(f"final carry {carry}")
            return "Column work: " + "; ".join(work) + "."
        width = max(len(left), len(right))
        borrow = 0
        work = []
        names = ("ones", "tens", "hundreds", "thousands", "ten-thousands")
        for index, (a, b) in enumerate(zip(
            left[::-1].ljust(width, "0"),
            right[::-1].ljust(width, "0"),
        )):
            difference = int(a) - int(b) - borrow
            next_borrow = int(difference < 0)
            adjusted = difference + 10 * next_borrow
            work.append(
                f"{names[index]} {a}-{b}-{borrow}={adjusted}, "
                f"borrow {next_borrow}"
            )
            borrow = next_borrow
        return "Column work: " + "; ".join(work) + "."
    return _plain_solution(record)


def render(record, format_name="plain"):
    if format_name not in {"plain", "reversed", "scratchpad"}:
        raise ValueError(f"Unknown training format: {format_name}")
    if "verified_response" in record:
        response = record["verified_response"]
        if not isinstance(response, str) or not response.strip():
            raise ValueError("Verified response must be nonempty text")
        if EOS in response:
            raise ValueError("Verified response must not contain the EOS marker")
        return f"{format_prompt(record['question'])} {response.strip()}{EOS}"
    solution = (
        _column_solution(record)
        if format_name == "scratchpad"
        else _plain_solution(record)
    )
    answer = str(record["answer"])
    if format_name == "reversed":
        answer = answer[::-1]
        marker = "Answer (reversed):"
    else:
        marker = "Answer:"
    return (
        f"{format_prompt(record['question'])} "
        f"{solution} {marker} {answer}{EOS}"
    )


def parse_answer(text):
    matches = list(re.finditer(
        r"Answer(?P<reversed> \(reversed\))?:\s*(-?\d+)(?![\w.])", text
    ))
    if not matches:
        return None
    match = matches[-1]
    value = match.group(2)
    if match.group("reversed"):
        sign = "-" if value.startswith("-") else ""
        value = sign + value.lstrip("-")[::-1]
    return int(value)
