import argparse
import json
import random
from pathlib import Path

from data_format import canonical_question

ARITHMETIC_OPS = ("add", "sub", "mul_digit")
CURRICULUM_LEVELS = {
    "level_1": ((0, 9), (10, 99)),
    "level_2": ((10, 99), (100, 999)),
    "level_3": ((100, 999), (1000, 9999)),
    "level_4": ((1000, 9999), (10000, 99999)),
}


def _make_problem(operation, lower, upper, rng, level):
    if operation == "add":
        left = rng.randint(lower, upper)
        right = rng.randint(lower, upper)
        answer = left + right
        question = f"What is {left} + {right}?"
        solution = f"Add the two numbers: {left} + {right} = {answer}."
    elif operation == "sub":
        left = rng.randint(max(lower, 1), upper)
        right = rng.randint(lower, left)
        answer = left - right
        question = f"What is {left} - {right}?"
        solution = f"Subtract the second number: {left} - {right} = {answer}."
    elif operation == "mul_digit":
        left = rng.randint(max(lower, 1), upper)
        right = rng.randint(0, 9)
        answer = left * right
        question = f"What is {left} * {right}?"
        solution = f"Multiply: {left} * {right} = {answer}."
    else:
        raise ValueError(f"Unknown arithmetic operation: {operation}")
    return {
        "op": operation,
        "level": level,
        "question": question,
        "solution": solution,
        "answer": answer,
    }


def _collect(operations, count_per_operation, bounds, rng, used_questions, level):
    lower, upper = bounds
    records = []
    for operation in operations:
        collected = 0
        attempts = 0
        max_attempts = max(1000, count_per_operation * 100)
        while collected < count_per_operation:
            attempts += 1
            if attempts > max_attempts:
                raise ValueError(
                    f"Could not generate {count_per_operation} unique "
                    f"{operation} examples for {level}; reduce the requested "
                    "count or increase the operand range"
                )
            record = _make_problem(operation, lower, upper, rng, level)
            key = canonical_question(record["question"])
            if key in used_questions:
                continue
            used_questions.add(key)
            records.append(record)
            collected += 1
    return records


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _read_reserved_questions(eval_dir):
    questions = set()
    eval_dir = Path(eval_dir)
    if not eval_dir.exists():
        return questions
    for path in sorted(eval_dir.rglob("eval*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                record = json.loads(line)
                if not isinstance(record, dict) or "question" not in record:
                    raise ValueError(
                        f"{path}:{line_number}: expected an object with a question"
                    )
                questions.add(canonical_question(record["question"]))
    return questions


def generate_curriculum(
    output_dir=Path("data/curriculum"),
    eval_dir=Path("eval/curriculum"),
    reserved_eval_dir=Path("eval"),
    train_per_operation=20,
    eval_per_operation=10,
    milestone_train_per_operation=1000,
    milestone_eval_per_operation=500,
    seed=1337,
):
    if min(
        train_per_operation,
        eval_per_operation,
        milestone_train_per_operation,
        milestone_eval_per_operation,
    ) < 1:
        raise ValueError("Training and evaluation counts must be positive")

    output_dir = Path(output_dir)
    eval_dir = Path(eval_dir)
    used_questions = _read_reserved_questions(reserved_eval_dir)
    train_rng = random.Random(seed)
    eval_rng = random.Random(seed + 1)
    cumulative_training = []
    paths = {}

    for level, (bounds, ood_bounds) in CURRICULUM_LEVELS.items():
        is_milestone_level = level == "level_4"
        level_train_count = (
            milestone_train_per_operation
            if is_milestone_level
            else train_per_operation
        )
        level_eval_count = (
            milestone_eval_per_operation
            if is_milestone_level
            else eval_per_operation
        )
        cumulative_training.extend(_collect(
            ARITHMETIC_OPS,
            level_train_count,
            bounds,
            train_rng,
            used_questions,
            level,
        ))
        level_train_path = output_dir / level / "train.jsonl"
        _write_jsonl(level_train_path, cumulative_training)

        level_eval_dir = eval_dir / level
        eval_id = _collect(
            ARITHMETIC_OPS,
            level_eval_count,
            bounds,
            eval_rng,
            used_questions,
            level,
        )
        eval_ood = _collect(
            ARITHMETIC_OPS,
            level_eval_count,
            ood_bounds,
            eval_rng,
            used_questions,
            level,
        )
        eval_id_path = level_eval_dir / "eval_id.jsonl"
        eval_ood_path = level_eval_dir / "eval_ood.jsonl"
        _write_jsonl(eval_id_path, eval_id)
        _write_jsonl(eval_ood_path, eval_ood)
        paths[level] = {
            "train": level_train_path,
            "eval_id": eval_id_path,
            "eval_ood": eval_ood_path,
        }
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Generate cumulative, staged arithmetic curriculum data."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/curriculum"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval/curriculum"))
    parser.add_argument("--reserved-eval-dir", type=Path, default=Path("eval"))
    parser.add_argument("--train-per-operation", type=int, default=20)
    parser.add_argument("--eval-per-operation", type=int, default=10)
    parser.add_argument("--milestone-train-per-operation", type=int, default=1000)
    parser.add_argument("--milestone-eval-per-operation", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    paths = generate_curriculum(
        output_dir=args.output_dir,
        eval_dir=args.eval_dir,
        reserved_eval_dir=args.reserved_eval_dir,
        train_per_operation=args.train_per_operation,
        eval_per_operation=args.eval_per_operation,
        milestone_train_per_operation=args.milestone_train_per_operation,
        milestone_eval_per_operation=args.milestone_eval_per_operation,
        seed=args.seed,
    )
    for level, level_paths in paths.items():
        for split, path in level_paths.items():
            print(f"{level} {split}: {path}")


if __name__ == "__main__":
    main()
