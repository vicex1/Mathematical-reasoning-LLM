import argparse
import json
import random
from pathlib import Path

from data_format import canonical_question, render

OPS = ("add", "sub", "mul_digit", "equation")


def make_problem(op, rng=None, ood=False):
    rng = rng or random.Random()
    low, high = (1000, 9999) if ood else (0, 999)

    if op == "add":
        a, b = rng.randint(low, high), rng.randint(low, high)
        answer = a + b
        question = f"What is {a} + {b}?"
        solution = f"Add the two numbers: {a} + {b} = {answer}."
    elif op == "sub":
        a = rng.randint(max(low, 1), high)
        b = rng.randint(low, a)
        answer = a - b
        question = f"What is {a} - {b}?"
        solution = f"Subtract the second number: {a} - {b} = {answer}."
    elif op == "mul_digit":
        a = rng.randint(max(low, 1), high)
        b = rng.randint(0, 9)
        answer = a * b
        question = f"What is {a} * {b}?"
        solution = f"Multiply: {a} * {b} = {answer}."
    elif op == "equation":
        offset = rng.randint(1, 9)
        x = rng.randint(max(low, 1), high)
        right_side = x + offset
        answer = x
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


def generate_dataset(
    output_dir,
    train_per_op=2500,
    eval_per_op=500,
    seed=1337,
    output_format="jsonl",
    eval_dir=Path("eval"),
    eval_seed=None,
    ood_seed=None,
    final_seed=None,
):
    if train_per_op < 1 or eval_per_op < 1:
        raise ValueError("train_per_op and eval_per_op must be positive")
    if output_format not in {"txt", "jsonl", "both"}:
        raise ValueError("output_format must be txt, jsonl, or both")

    train_rng = random.Random(seed)
    eval_rng = random.Random(seed + 1 if eval_seed is None else eval_seed)
    ood_rng = random.Random(seed + 2 if ood_seed is None else ood_seed)
    final_rng = random.Random(seed + 3 if final_seed is None else final_seed)
    used_questions = set()

    def collect(op, count, rng, ood=False):
        problems = []
        while len(problems) < count:
            problem = make_problem(op, rng, ood=ood)
            key = canonical_question(problem["question"])
            if key in used_questions:
                continue
            used_questions.add(key)
            problems.append(problem)
        return problems

    train = [p for op in OPS for p in collect(op, train_per_op, train_rng)]
    eval_id = [p for op in OPS for p in collect(op, eval_per_op, eval_rng)]
    eval_ood = [
        p for op in OPS for p in collect(op, eval_per_op, ood_rng, ood=True)
    ]
    eval_final = [
        p for op in OPS for p in collect(op, eval_per_op, final_rng, ood=True)
    ]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "synthetic_train.txt"
    train_jsonl_path = output_dir / "train_json" / "synthetic_train.jsonl"
    if output_format in {"txt", "both"}:
        train_path.write_text(
            "\n\n".join(render(problem) for problem in train) + "\n",
            encoding="utf-8",
        )
    if output_format in {"jsonl", "both"}:
        train_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        train_jsonl_path.write_text(
            "".join(json.dumps(problem) + "\n" for problem in train),
            encoding="utf-8",
        )

    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_id_path = eval_dir / "eval_id.jsonl"
    eval_id_path.write_text(
        "".join(json.dumps(problem) + "\n" for problem in eval_id),
        encoding="utf-8",
    )
    eval_ood_path = eval_dir / "eval_ood.jsonl"
    eval_ood_path.write_text(
        "".join(json.dumps(problem) + "\n" for problem in eval_ood),
        encoding="utf-8",
    )
    final_path = eval_dir / "eval_final.jsonl"
    final_path.write_text(
        "".join(json.dumps(problem) + "\n" for problem in eval_final),
        encoding="utf-8",
    )
    return (
        train_path if output_format in {"txt", "both"} else train_jsonl_path,
        eval_id_path,
        eval_ood_path,
    )


def main():
    parser = argparse.ArgumentParser(description="Generate verified synthetic math data.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-per-op", type=int, default=2500)
    parser.add_argument("--eval-per-op", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--ood-seed", type=int)
    parser.add_argument("--final-seed", type=int)
    parser.add_argument("--format", choices=("txt", "jsonl", "both"), default="jsonl")
    parser.add_argument("--eval-dir", type=Path, default=Path("eval"))
    args = parser.parse_args()
    paths = generate_dataset(
        args.output_dir,
        args.train_per_op,
        args.eval_per_op,
        args.seed,
        args.format,
        args.eval_dir,
        args.eval_seed,
        args.ood_seed,
        args.final_seed,
    )
    for path in paths:
        print(f"Wrote {path}")
    print(f"Wrote {args.eval_dir / 'eval_final.jsonl'}")


if __name__ == "__main__":
    main()
