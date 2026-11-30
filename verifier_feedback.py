import argparse
import json
import random
from pathlib import Path

import torch

from data_format import canonical_question, parse_answer
from math_solver import calculate_expected_answer
from model import complete_batch, default_device, format_prompt, load_checkpoint
from train import _read_jsonl_records


def _assert_training_source(source_path, eval_dir):
    source_path = Path(source_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Training source does not exist: {source_path}")
    if source_path.name.lower().startswith("eval") or any(
        part.lower() in {"eval", "validation", "valid", "test"}
        for part in source_path.parts
    ):
        raise ValueError("Verifier feedback accepts training data only")

    questions = {
        canonical_question(record["question"])
        for record in _read_jsonl_records(
            source_path, {"op", "question", "answer"}
        )
    }
    for path in sorted(Path(eval_dir).rglob("eval*.jsonl")):
        for line_number, record in enumerate(
            _read_jsonl_records(path, {"question"}), start=1
        ):
            if canonical_question(record["question"]) in questions:
                raise ValueError(
                    f"Training question from {path}:{line_number} also appears "
                    "in evaluation data"
                )
    return questions


def verify_attempt(record, generated_text):
    expected = calculate_expected_answer(record["question"])
    if expected is None:
        raise ValueError(
            f"Question is outside the exact verifier's scope: "
            f"{record['question']!r}"
        )
    if int(record["answer"]) != expected:
        raise ValueError(
            f"Training label disagrees with exact verifier for "
            f"{record['question']!r}"
        )
    if not isinstance(generated_text, str):
        raise TypeError("Generated attempt must be text")
    if parse_answer(generated_text) != expected:
        return None

    accepted = dict(record)
    accepted["verified_response"] = f"Answer: {expected}"
    return accepted


def collect_verified_attempts(
    model,
    tokenizer,
    device,
    records,
    max_attempts=5,
    temperature=0.8,
    max_new_tokens=160,
    batch_size=16,
):
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if temperature < 0:
        raise ValueError("temperature must be nonnegative")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    pending = list(enumerate(records))
    accepted_records = {}
    for attempts_used in range(1, max_attempts + 1):
        groups = {}
        for index, record in pending:
            prompt = format_prompt(record["question"])
            groups.setdefault(len(prompt), []).append((index, record, prompt))
        next_pending = []
        for group in groups.values():
            for offset in range(0, len(group), batch_size):
                batch = group[offset:offset + batch_size]
                outputs = complete_batch(
                    model,
                    tokenizer,
                    device,
                    [prompt for _, _, prompt in batch],
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                for (index, record, _), generated in zip(batch, outputs):
                    accepted = verify_attempt(record, generated)
                    if accepted is None:
                        next_pending.append((index, record))
                    else:
                        accepted["attempts_used"] = attempts_used
                        accepted_records[index] = accepted
        pending = next_pending
        if not pending:
            break
    return [accepted_records[index] for index in sorted(accepted_records)]


def main():
    parser = argparse.ArgumentParser(
        description="Keep only model attempts accepted by the exact math verifier."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=Path("eval"))
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if args.max_attempts < 1 or args.max_new_tokens < 1 or args.batch_size < 1:
        raise SystemExit("attempt, token, and batch sizes must be positive")
    if args.temperature < 0:
        raise SystemExit("temperature must be nonnegative")
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("Output must not overwrite the training source")
    try:
        args.output.resolve().relative_to(args.eval_dir.resolve())
    except ValueError:
        pass
    else:
        raise SystemExit("Output must not be written inside the evaluation directory")
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    _assert_training_source(args.input, args.eval_dir)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = default_device() if args.device == "auto" else args.device
    model, tokenizer, device = load_checkpoint(args.checkpoint, device=device)
    records = _read_jsonl_records(
        args.input, {"op", "question", "answer"}
    )
    accepted = collect_verified_attempts(
        model,
        tokenizer,
        device,
        records,
        max_attempts=args.max_attempts,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(record) + "\n" for record in accepted),
        encoding="utf-8",
    )
    print(
        f"Verified {len(accepted)}/{len(records)} examples; "
        f"saved {args.output}"
    )


if __name__ == "__main__":
    main()
