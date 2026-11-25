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
from evaluate import evaluate_records, wilson_interval
from train import _read_jsonl_records, load_training_sources, split_records
from model import default_device, load_checkpoint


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


def _aggregate(results):
    summary = {}
    for format_name in FORMATS:
        runs = [result for result in results if result["format"] == format_name]
        if not runs:
            continue
        summary[format_name] = {}
        for split in ("eval_id", "eval_ood", "memorisation_sample"):
            for metric in ("exact_match_accuracy", "well_formed_rate"):
                values = [run[split][metric] for run in runs]
                summary[format_name][f"{split}_{metric}"] = {
                    "mean": statistics.mean(values),
                    "seed_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "seeds": len(values),
                }
        for split in ("eval_id", "eval_ood"):
            for baseline_name in ("lookup_table", "character_5gram"):
                for metric in ("exact_match_accuracy", "well_formed_rate"):
                    values = [
                        run["baselines"][split][baseline_name][metric]
                        for run in runs
                    ]
                    summary[format_name][
                        f"{split}_{baseline_name}_{metric}"
                    ] = {
                        "mean": statistics.mean(values),
                        "seed_sd": (
                            statistics.stdev(values) if len(values) > 1 else 0.0
                        ),
                        "seeds": len(values),
                    }
        gaps = [run["memorisation_gap"]["value"] for run in runs]
        summary[format_name]["memorisation_gap"] = {
            "mean": statistics.mean(gaps),
            "seed_sd": statistics.stdev(gaps) if len(gaps) > 1 else 0.0,
            "seeds": len(gaps),
        }
    return summary


def run(args):
    device = default_device() if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(args.cpu_threads)
    train_path = Path(args.train_jsonl)
    train_dir = train_path.parent
    eval_dir = Path(args.eval_dir)
    id_records = _read_records(eval_dir / "eval_id.jsonl")
    ood_records = _read_records(eval_dir / "eval_ood.jsonl")
    results = []

    for format_name in args.formats:
        sources = load_training_sources(
            train_dir.parent, train_dir, data_format=format_name
        )
        by_question = {
            record["question"]: record for record in _read_records(train_path)
        }
        for seed in args.seeds:
            # Training splits vary with the run seed, while the final test sets stay fixed.
            seeded_train, seeded_validation = split_records(sources, seed=seed)
            train_rows = [by_question[q] for _, q in seeded_train]
            if not train_rows or not seeded_validation:
                raise RuntimeError("Training and validation splits must be non-empty")
            checkpoint = Path(args.output_dir) / f"{format_name}-{seed}.pt"
            print(f"Training {format_name}, seed {seed}", flush=True)
            command = [
                sys.executable, str(ROOT / "train.py"),
                "--steps", str(args.steps),
                "--batch-size", str(args.batch_size),
                "--block-size", str(args.block_size),
                "--eval-interval", str(args.eval_interval),
                "--eval-iters", str(args.eval_iters),
                "--seed", str(seed),
                "--n-embd", str(args.n_embd),
                "--n-head", str(args.n_head),
                "--n-layer", str(args.n_layer),
                "--dropout", str(args.dropout),
                "--data-dir", str(train_dir.parent),
                "--train-jsonl-dir", str(train_dir),
                "--eval-dir", str(eval_dir),
                "--data-format", format_name,
                "--checkpoint", str(checkpoint),
                "--device", device,
                "--cpu-threads", str(args.cpu_threads),
            ]
            subprocess.run(command, cwd=ROOT, check=True)
            model, tokenizer, device = load_checkpoint(checkpoint, device=device)
            model.eval()
            id_metrics = evaluate_records(
                model, tokenizer, device, id_records,
                max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size,
            )
            ood_metrics = evaluate_records(
                model, tokenizer, device, ood_records,
                max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size,
            )
            probe_rows = _probe_sample(train_rows, seed)
            probe_metrics = evaluate_records(
                model, tokenizer, device, probe_rows,
                max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size,
            )
            gap = (
                probe_metrics["exact_match_accuracy"]
                - id_metrics["exact_match_accuracy"]
            )
            baseline = {
                "eval_id": evaluate_baselines(train_rows, id_records, format_name),
                "eval_ood": evaluate_baselines(train_rows, ood_records, format_name),
            }
            print(f"Evaluated {format_name}, seed {seed}", flush=True)
            results.append({
                "format": format_name,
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
                "baselines": baseline,
            })
            del model

    report = {
        "protocol": {
            "runner_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "formats": args.formats,
            "seeds": args.seeds,
            "steps": args.steps,
            "device": device,
            "cpu_threads": args.cpu_threads,
            "torch_version": torch.__version__,
            "batch_size": args.batch_size,
            "block_size": args.block_size,
            "eval_interval": args.eval_interval,
            "eval_iters": args.eval_iters,
            "model": {
                "n_embd": args.n_embd,
                "n_head": args.n_head,
                "n_layer": args.n_layer,
                "dropout": args.dropout,
            },
            "eval_batch_size": args.eval_batch_size,
            "max_new_tokens": args.max_new_tokens,
            "probe_per_operation": 100,
            "dataset_generation_seeds": [1337, 1338, 1339],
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
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=5)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=180)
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
