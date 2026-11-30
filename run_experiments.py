import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

import torch

from baselines import evaluate_baselines
from data_format import render
from evaluate import evaluate_records, wilson_interval
from train import _read_jsonl_records, load_training_sources, split_records
from model import (
    EOS,
    complete,
    default_device,
    format_prompt,
    load_checkpoint,
)


ROOT = Path(__file__).resolve().parent
FORMATS = ("plain", "reversed", "scratchpad")


def _read_records(path):
    return _read_jsonl_records(path, {"op", "question", "answer", "solution"})


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_sample(rows, seed, per_operation=100):
    rng = random.Random(seed)
    sample = []
    for operation in sorted({record["op"] for record in rows}):
        examples = [record for record in rows if record["op"] == operation]
        sample.extend(rng.sample(examples, min(per_operation, len(examples))))
    return sample


def _gap_interval(train_metrics, heldout_metrics):
    train_p = train_metrics["exact_match_accuracy"]
    heldout_p = heldout_metrics["exact_match_accuracy"]
    train_n = train_metrics["count"]
    heldout_n = heldout_metrics["count"]
    train_low, train_high = wilson_interval(
        train_metrics["correct"], train_n
    )
    heldout_low, heldout_high = wilson_interval(
        heldout_metrics["correct"], heldout_n
    )
    gap = train_p - heldout_p
    lower = gap - (
        (train_p - train_low) ** 2 + (heldout_high - heldout_p) ** 2
    ) ** 0.5
    upper = gap + (
        (train_high - train_p) ** 2 + (heldout_p - heldout_low) ** 2
    ) ** 0.5
    return [lower, upper]


def _answer_digit_positions(text, format_name):
    marker = (
        "Answer (reversed):" if format_name == "reversed" else "Answer:"
    )
    marker_index = text.rfind(marker)
    if marker_index < 0:
        raise ValueError(f"Rendered answer marker not found for {format_name}")
    answer_start = marker_index + len(marker)
    answer_text = text[answer_start:].split(EOS, 1)[0]
    answer = answer_text.strip()
    answer_start += len(answer_text) - len(answer_text.lstrip())
    positions = [
        position
        for position in range(answer_start, answer_start + len(answer))
        if text[position].isdigit()
    ]
    if not positions:
        raise ValueError(f"Rendered answer has no digits for {format_name}")
    return positions


def teacher_forced_answer_digit_accuracy(
    model, tokenizer, device, records, format_name, batch_size=64
):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    grouped = {}
    for record in records:
        text = render(record, format_name)
        ids = tokenizer.encode(text)
        if len(ids) > model.block_size:
            raise ValueError(
                f"Rendered example length {len(ids)} exceeds "
                f"block_size {model.block_size}"
            )
        positions = _answer_digit_positions(text, format_name)
        grouped.setdefault(len(ids), []).append((ids, positions))

    if not grouped:
        raise ValueError("At least one record is required")
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    try:
        with torch.no_grad():
            for entries in grouped.values():
                for offset in range(0, len(entries), batch_size):
                    batch = entries[offset:offset + batch_size]
                    inputs = torch.tensor(
                        [ids[:-1] for ids, _ in batch],
                        dtype=torch.long,
                        device=device,
                    )
                    logits, _ = model(inputs)
                    predictions = logits.argmax(dim=-1)
                    rows = []
                    target_positions = []
                    expected_ids = []
                    for row, (ids, positions) in enumerate(batch):
                        for position in positions:
                            if position == 0:
                                raise ValueError(
                                    "Answer digit has no preceding input token"
                                )
                            rows.append(row)
                            target_positions.append(position - 1)
                            expected_ids.append(ids[position])
                    row_ids = torch.tensor(rows, dtype=torch.long, device=device)
                    token_positions = torch.tensor(
                        target_positions, dtype=torch.long, device=device
                    )
                    expected = torch.tensor(
                        expected_ids, dtype=torch.long, device=device
                    )
                    correct += int(
                        (
                            predictions[row_ids, token_positions] == expected
                        ).sum().item()
                    )
                    total += len(expected_ids)
    finally:
        model.train(was_training)
    return {
        "correct": correct,
        "count": total,
        "accuracy": correct / total,
    }


def _aggregate(results):
    summary = {}
    position_encodings = sorted({
        run["position_encoding"] for run in results
    })
    for position_encoding in position_encodings:
        for format_name in FORMATS:
            runs = [
                result for result in results
                if result["format"] == format_name
                and result["position_encoding"] == position_encoding
            ]
            if not runs:
                continue
            key = (
                format_name if len(position_encodings) == 1
                else f"{position_encoding}/{format_name}"
            )
            summary[key] = {}
            for split in ("eval_id", "eval_ood", "memorisation_sample"):
                for metric in ("exact_match_accuracy", "well_formed_rate"):
                    values = [run[split][metric] for run in runs]
                    summary[key][f"{split}_{metric}"] = {
                        "mean": statistics.mean(values),
                        "seed_sd": (
                            statistics.stdev(values) if len(values) > 1 else 0.0
                        ),
                        "seeds": len(values),
                    }
            for split in ("eval_id", "eval_ood"):
                for baseline_name in (
                    "lookup_table",
                    "character_5gram",
                    "algorithmic",
                ):
                    for metric in ("exact_match_accuracy", "well_formed_rate"):
                        values = [
                            run["baselines"][split][baseline_name][metric]
                            for run in runs
                        ]
                        summary[key][
                            f"{split}_{baseline_name}_{metric}"
                        ] = {
                            "mean": statistics.mean(values),
                            "seed_sd": (
                                statistics.stdev(values) if len(values) > 1
                                else 0.0
                            ),
                            "seeds": len(values),
                        }
            gaps = [run["memorisation_gap"]["value"] for run in runs]
            summary[key]["memorisation_gap"] = {
                "mean": statistics.mean(gaps),
                "seed_sd": (
                    statistics.stdev(gaps) if len(gaps) > 1 else 0.0
                ),
                "seeds": len(gaps),
            }
    return summary


def run(args):
    device = default_device() if args.device == "auto" else args.device
    eval_device = (
        default_device() if args.eval_device == "auto" else args.eval_device
    )
    if "cpu" in {device, eval_device}:
        torch.set_num_threads(args.cpu_threads)
    train_path = Path(args.train_jsonl)
    train_dir = train_path.parent
    checkpoint_dir = Path(args.checkpoint_dir or args.output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = Path(args.eval_dir)
    id_records = _read_records(eval_dir / "eval_id.jsonl")
    ood_records = _read_records(eval_dir / "eval_ood.jsonl")
    results = []
    by_question = {
        record["question"]: record for record in _read_records(train_path)
    }

    for position_encoding in args.position_encodings:
        for format_name in args.formats:
            sources = load_training_sources(
                train_dir.parent, train_dir, data_format=format_name
            )
            for seed in args.seeds:
                seeded_train, seeded_validation = split_records(
                    sources, seed=seed
                )
                train_rows = [by_question[q] for _, q in seeded_train]
                if not train_rows or not seeded_validation:
                    raise RuntimeError(
                        "Training and validation splits must be non-empty"
                    )
                checkpoint_name = (
                    f"{format_name}-{seed}.pt"
                    if position_encoding == "learned_absolute"
                    and len(args.position_encodings) == 1
                    else f"{format_name}-{position_encoding}-{seed}.pt"
                )
                checkpoint = checkpoint_dir / checkpoint_name
                print(
                    f"Training {format_name} with {position_encoding} "
                    f"positions, seed {seed}",
                    flush=True,
                )
                command = [
                    sys.executable,
                    str(ROOT / "train.py"),
                    "--steps", str(args.steps),
                    "--batch-size", str(args.batch_size),
                    "--block-size", str(args.block_size),
                    "--checkpoint-interval", str(args.checkpoint_interval),
                    "--lr", str(args.learning_rate),
                    "--eval-interval", str(args.eval_interval),
                    "--eval-iters", str(args.eval_iters),
                    "--warmup-steps", str(args.warmup_steps),
                    "--seed", str(seed),
                    "--n-embd", str(args.n_embd),
                    "--n-head", str(args.n_head),
                    "--n-layer", str(args.n_layer),
                    "--dropout", str(args.dropout),
                    "--position-encoding", position_encoding,
                    "--data-dir", str(train_dir.parent),
                    "--train-jsonl-dir", str(train_dir),
                    "--eval-dir", str(eval_dir),
                    "--data-format", format_name,
                    "--checkpoint", str(checkpoint),
                    "--device", device,
                    "--cpu-threads", str(args.cpu_threads),
                ]
                subprocess.run(command, cwd=ROOT, check=True)
                train_config = json.loads(
                    checkpoint.with_suffix(".json").read_text(encoding="utf-8")
                )
                model, tokenizer, _ = load_checkpoint(
                    checkpoint, device=eval_device
                )
                model.eval()
                id_metrics = evaluate_records(
                    model,
                    tokenizer,
                    eval_device,
                    id_records,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.eval_batch_size,
                )
                ood_metrics = evaluate_records(
                    model,
                    tokenizer,
                    eval_device,
                    ood_records,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.eval_batch_size,
                )
                probe_rows = _probe_sample(train_rows, seed)
                probe_metrics = evaluate_records(
                    model,
                    tokenizer,
                    eval_device,
                    probe_rows,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.eval_batch_size,
                )
                train_digit_accuracy = teacher_forced_answer_digit_accuracy(
                    model, tokenizer, eval_device, train_rows, format_name
                )
                id_digit_accuracy = teacher_forced_answer_digit_accuracy(
                    model, tokenizer, eval_device, id_records, format_name
                )
                gap = (
                    probe_metrics["exact_match_accuracy"]
                    - id_metrics["exact_match_accuracy"]
                )
                baseline = {
                    "eval_id": evaluate_baselines(
                        train_rows, id_records, format_name
                    ),
                    "eval_ood": evaluate_baselines(
                        train_rows, ood_records, format_name
                    ),
                }
                print(
                    f"Evaluated {format_name} with {position_encoding} "
                    f"positions, seed {seed}",
                    flush=True,
                )
                results.append({
                    "format": format_name,
                    "position_encoding": position_encoding,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "eval_id": id_metrics,
                    "eval_ood": ood_metrics,
                    "memorisation_sample": probe_metrics,
                    "memorisation_gap": {
                        "value": gap,
                        "ci95": _gap_interval(probe_metrics, id_metrics),
                        "train_sample": probe_metrics["exact_match_accuracy"],
                        "heldout": id_metrics["exact_match_accuracy"],
                    },
                    "training_curve": train_config["loss_curve"],
                    "teacher_forced_answer_digit_accuracy": {
                        "train": train_digit_accuracy,
                        "eval_id": id_digit_accuracy,
                    },
                    "baselines": baseline,
                })
                if seed == args.seeds[0]:
                    raw_id_samples = []
                    for record in id_records[:5]:
                        prompt = format_prompt(record["question"])
                        output = complete(
                            model,
                            tokenizer,
                            eval_device,
                            prompt,
                            max_new_tokens=args.max_new_tokens,
                            temperature=0,
                        )
                        prompt_tokens = len(tokenizer.encode(prompt))
                        output_tokens = len(tokenizer.encode(output))
                        raw_id_samples.append({
                            "question": record["question"],
                            "prompt": prompt,
                            "output": output,
                            "prompt_tokens": prompt_tokens,
                            "output_tokens": output_tokens,
                            "total_tokens": prompt_tokens + output_tokens,
                            "exceeds_block_size": (
                                prompt_tokens + output_tokens > args.block_size
                            ),
                            "exceeds_max_new_tokens": (
                                output_tokens > args.max_new_tokens
                            ),
                            "generation_limit_reached": (
                                output_tokens == args.max_new_tokens
                            ),
                        })
                    results[-1]["raw_id_samples"] = raw_id_samples
                del model

    report = {
        "protocol": {
            "runner_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "formats": args.formats,
            "position_encodings": args.position_encodings,
            "seeds": args.seeds,
            "steps": args.steps,
            "device": device,
            "evaluation_device": eval_device,
            "cpu_threads": args.cpu_threads,
            "torch_version": torch.__version__,
            "batch_size": args.batch_size,
            "block_size": args.block_size,
            "checkpoint_interval": args.checkpoint_interval,
            "eval_interval": args.eval_interval,
            "eval_iters": args.eval_iters,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "model": {
                "n_embd": args.n_embd,
                "n_head": args.n_head,
                "n_layer": args.n_layer,
                "dropout": args.dropout,
                "position_encoding": args.position_encodings,
            },
            "eval_batch_size": args.eval_batch_size,
            "max_new_tokens": args.max_new_tokens,
            "probe_per_operation": 100,
            "dataset_generation_seeds": args.dataset_generation_seeds,
            "data_sha256": {
                "training": _sha256(train_path),
                "eval_id": _sha256(eval_dir / "eval_id.jsonl"),
                "eval_ood": _sha256(eval_dir / "eval_ood.jsonl"),
            },
            "training_examples": sum(
                1 for _ in _read_records(train_path)
            ),
            "id_examples": len(id_records),
            "ood_examples": len(ood_records),
        },
        "runs": results,
        "summary": _aggregate(results),
    }
    output_path = Path(args.output_dir) / "experiment_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output_path}")
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train_json/synthetic_train.jsonl"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ablation"))
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument(
        "--position-encodings",
        nargs="+",
        choices=("learned_absolute", "rotary"),
        default=["learned_absolute"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--checkpoint-interval", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument(
        "--eval-device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument(
        "--dataset-generation-seeds",
        nargs=3,
        type=int,
        default=[1337, 1338, 1339],
    )
    args = parser.parse_args()
    if (
        args.steps < 1
        or args.cpu_threads < 1
        or args.eval_batch_size < 1
        or len(set(args.seeds)) < 3
    ):
        raise SystemExit("Require positive steps and at least three seeds")
    run(args)


if __name__ == "__main__":
    main()
