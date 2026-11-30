import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from data_format import parse_answer
from generate_data import OPS
from model import complete_batch, default_device, format_prompt, load_checkpoint
from train import _read_jsonl_records


def _rate(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def wilson_interval(correct, total, z=1.96):
    if total == 0:
        return (0.0, 0.0)
    proportion = correct / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def evaluate_records(
    model, tokenizer, device, records, max_new_tokens=300, batch_size=16
):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    prompts = [format_prompt(record["question"]) for record in records]
    grouped = {}
    for index, prompt in enumerate(prompts):
        grouped.setdefault(len(prompt), []).append(index)
    outputs = [None] * len(records)
    for indices in grouped.values():
        for offset in range(0, len(indices), batch_size):
            batch_indices = indices[offset:offset + batch_size]
            batch_prompts = [prompts[index] for index in batch_indices]
            batch_outputs = complete_batch(
                model,
                tokenizer,
                device,
                batch_prompts,
                max_new_tokens=max_new_tokens,
                temperature=0,
            )
            for index, output in zip(batch_indices, batch_outputs):
                outputs[index] = output

    predictions = [parse_answer(output) for output in outputs]
    return summarize_predictions(records, predictions, outputs)


def summarize_predictions(records, predictions, outputs=None):
    metrics = {
        op: {"count": 0, "correct": 0, "well_formed": 0, "failures": []}
        for op in OPS
    }
    digit_bands = {}
    if outputs is None:
        outputs = ["" if predicted is None else str(predicted) for predicted in predictions]
    for record, predicted, output in zip(records, predictions, outputs):
        op = record["op"]
        if op not in metrics:
            metrics[op] = {
                "count": 0,
                "correct": 0,
                "well_formed": 0,
                "failures": [],
            }
        expected = int(record["answer"])
        result = metrics[op]
        result["count"] += 1
        if predicted is not None:
            result["well_formed"] += 1
        if predicted == expected:
            result["correct"] += 1
        elif len(result["failures"]) < 5:
            result["failures"].append({
                "question": record["question"],
                "expected": expected,
                "predicted": predicted,
                "output": output,
            })

        operands = [int(value) for value in re.findall(r"\d+", record["question"])]
        operand_digits = max((len(str(value)) for value in operands), default=0)
        if operand_digits <= 3:
            digit_band = "1-3_digit_operands"
        elif operand_digits == 4:
            digit_band = "4_digit_operands"
        else:
            digit_band = "5_plus_digit_operands"
        band = digit_bands.setdefault(
            digit_band,
            {"count": 0, "correct": 0, "well_formed": 0, "failures": []},
        )
        band["count"] += 1
        if predicted is not None:
            band["well_formed"] += 1
        if predicted == expected:
            band["correct"] += 1
        elif len(band["failures"]) < 5:
            band["failures"].append({
                "question": record["question"],
                "expected": expected,
                "predicted": predicted,
                "output": output,
            })

    total = sum(result["count"] for result in metrics.values())
    correct = sum(result["correct"] for result in metrics.values())
    well_formed = sum(result["well_formed"] for result in metrics.values())
    for result in metrics.values():
        result["exact_match_accuracy"] = _rate(
            result["correct"], result["count"]
        )
        result["well_formed_rate"] = _rate(
            result["well_formed"], result["count"]
        )
        result["exact_match_ci95"] = wilson_interval(
            result["correct"], result["count"]
        )
        result["well_formed_ci95"] = wilson_interval(
            result["well_formed"], result["count"]
        )
    for result in digit_bands.values():
        result["exact_match_accuracy"] = _rate(
            result["correct"], result["count"]
        )
        result["well_formed_rate"] = _rate(
            result["well_formed"], result["count"]
        )
        result["exact_match_ci95"] = wilson_interval(
            result["correct"], result["count"]
        )
        result["well_formed_ci95"] = wilson_interval(
            result["well_formed"], result["count"]
        )
    overall_accuracy_ci = wilson_interval(correct, total)
    overall_well_formed_ci = wilson_interval(well_formed, total)
    return {
        "count": total,
        "correct": correct,
        "exact_match_accuracy": _rate(correct, total),
        "well_formed": well_formed,
        "well_formed_rate": _rate(well_formed, total),
        "exact_match_ci95": overall_accuracy_ci,
        "well_formed_ci95": overall_well_formed_ci,
        "per_op": metrics,
        "per_operand_digit_band": digit_bands,
    }


def evaluate_checkpoint(
    checkpoint,
    eval_dir=Path("eval"),
    limit=None,
    max_new_tokens=300,
    batch_size=16,
    device="auto",
    include_final=False,
):
    if device == "auto":
        device = default_device()
    model, tokenizer, device = load_checkpoint(checkpoint, device=device)
    sets = {}
    set_names = ["eval_id", "eval_ood"]
    if include_final:
        set_names.append("eval_final")
    data_hashes = {}
    for set_name in set_names:
        path = Path(eval_dir) / f"{set_name}.jsonl"
        records = _read_jsonl_records(path, {"op", "question", "answer"})
        if limit is not None:
            records = records[:limit]
        data_hashes[set_name] = hashlib.sha256(path.read_bytes()).hexdigest()
        sets[set_name] = evaluate_records(
            model, tokenizer, device, records, max_new_tokens, batch_size
        )
    return {
        "checkpoint": str(checkpoint),
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "device": device,
        "evaluation_data_sha256": data_hashes,
        "sets": sets,
    }


def _print_results(results):
    for set_name, metrics in results["sets"].items():
        print(
            f"{set_name}: exact-match accuracy "
            f"{metrics['correct']}/{metrics['count']} "
            f"({metrics['exact_match_accuracy']:.3f}); "
            f"95% Wilson CI {metrics['exact_match_ci95']}; "
            f"well-formed {metrics['well_formed']}/{metrics['count']} "
            f"({metrics['well_formed_rate']:.3f})"
        )
        for op, result in metrics["per_op"].items():
            print(
                f"  {op}: {result['correct']}/{result['count']} "
                f"({result['exact_match_accuracy']:.3f})"
                f" CI {result['exact_match_ci95']}"
            )
            for failure in result["failures"]:
                print(
                    f"    FAIL {failure['question']} "
                    f"(expected {failure['expected']}, "
                    f"predicted {failure['predicted']})\n"
                    f"    output: {failure['output']}"
                )
        for band, result in metrics["per_operand_digit_band"].items():
            print(
                f"  {band}: {result['correct']}/{result['count']} "
                f"({result['exact_match_accuracy']:.3f})"
                f" CI {result['exact_match_ci95']}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/math_transformer.pt"),
    )
    parser.add_argument("--eval-dir", type=Path, default=Path("eval"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--include-final",
        action="store_true",
        help="Evaluate eval_final.jsonl for final reporting only; do not use for model selection",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("limit must be positive")
    if args.max_new_tokens < 1:
        raise SystemExit("max-new-tokens must be positive")
    if args.batch_size < 1:
        raise SystemExit("batch-size must be positive")
    if args.cpu_threads < 1:
        raise SystemExit("cpu-threads must be positive")
    if args.device == "cpu":
        import torch

        torch.set_num_threads(args.cpu_threads)

    results = evaluate_checkpoint(
        args.checkpoint,
        eval_dir=args.eval_dir,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        device=args.device,
        include_final=args.include_final,
    )
    _print_results(results)
    results_path = args.checkpoint.parent / "eval_results.json"
    results_path.write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {results_path}")


if __name__ == "__main__":
    main()
