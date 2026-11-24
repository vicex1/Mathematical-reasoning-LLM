import argparse
import json
import random
from pathlib import Path

from model import EOS

OPS = ("add", "sub", "mul_digit", "equation")


def make_problem(op, rng=None, ood=False):
    rng = rng or random.Random()
    low, high = (1000, 9999) if ood else (0, 999)

    if op == "add":
        a, b = rng.randint(low, high), rng.randint(low, high)
        answer = a + b
        assert answer == a + b
        question = f"What is {a} + {b}?"
        solution = f"Add the two numbers: {a} + {b} = {answer}."
    elif op == "sub":
        a = rng.randint(max(low, 1), high)
        b = rng.randint(low, a)
        answer = a - b
        assert answer == a - b
        question = f"What is {a} - {b}?"
        solution = f"Subtract the second number: {a} - {b} = {answer}."
    elif op == "mul_digit":
        a = rng.randint(max(low, 1), high)
        b = rng.randint(0, 9)
        answer = a * b
        assert answer == a * b
        question = f"What is {a} * {b}?"
        solution = f"Multiply: {a} * {b} = {answer}."
    elif op == "equation":
        offset = rng.randint(1, 9)
        x = rng.randint(max(low, 1), high)
        right_side = x + offset
        answer = x
        assert answer + offset == right_side
        question = f"Solve for x: x + {offset} = {right_side}."
        solution = (
            f"Subtract {offset} from both sides: "
            f"x = {right_side} - {offset} = {answer}."
        )
    else:
        raise ValueError(f"Unknown operation: {op}")

    return {
        "op": op,
        "question": question,
        "solution": solution,
        "answer": answer,
    }


def render(problem):
    return (
        f"User: {problem['question']}\n"
        f"Assistant: {problem['solution']} Answer: {problem['answer']}{EOS}"
    )


def generate_dataset(output_dir, train_per_op=200, eval_per_op=50, seed=1337):
    if train_per_op < 1 or eval_per_op < 1:
        raise ValueError("train_per_op and eval_per_op must be positive")

    rng = random.Random(seed)
    used_questions = set()

    def collect(op, count, ood=False):
        problems = []
        while len(problems) < count:
            problem = make_problem(op, rng, ood=ood)
            if problem["question"] in used_questions:
                continue
            used_questions.add(problem["question"])
            problems.append(problem)
        return problems

    train = [p for op in OPS for p in collect(op, train_per_op)]
    eval_id = [p for op in OPS for p in collect(op, eval_per_op)]
    eval_ood = [p for op in OPS for p in collect(op, eval_per_op, ood=True)]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "synthetic_train.txt"
    train_path.write_text(
        "\n\n".join(render(problem) for problem in train) + "\n",
        encoding="utf-8",
    )
    eval_id_path = output_dir / "eval_id.jsonl"
    eval_id_path.write_text(
        "".join(json.dumps(problem) + "\n" for problem in eval_id),
        encoding="utf-8",
    )
    eval_ood_path = output_dir / "eval_ood.jsonl"
    eval_ood_path.write_text(
        "".join(json.dumps(problem) + "\n" for problem in eval_ood),
        encoding="utf-8",
    )
    return train_path, eval_id_path, eval_ood_path


def main():
    parser = argparse.ArgumentParser(description="Generate verified synthetic math data.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-per-op", type=int, default=200)
    parser.add_argument("--eval-per-op", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    paths = generate_dataset(
        args.output_dir, args.train_per_op, args.eval_per_op, args.seed
    )
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
