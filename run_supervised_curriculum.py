import argparse
import json
from pathlib import Path
import sys
import tempfile

import torch

from curriculum import CURRICULUM_LEVELS, generate_curriculum
from run_curriculum import (
    BATCH_SIZE,
    BLOCK_SIZE,
    EVAL_INTERVAL,
    EVAL_ITERS,
    LEARNING_RATE,
    MODEL_CONFIG,
    MODEL_SEEDS,
    STEPS_PER_STAGE,
    _evaluate_seed,
    _read_split,
    _run_stage,
    _sha256,
    _source_hashes,
    _write_json,
)


def _add_guard_file(guard_dir, source, index):
    source = Path(source).resolve()
    link = Path(guard_dir) / f"eval_reserved_{index:05d}.jsonl"
    link.symlink_to(source)


def _add_level4_training_questions(guard_dir, source, index):
    destination = Path(guard_dir) / f"eval_reserved_{index:05d}.jsonl"
    records = []
    with Path(source).open(encoding="utf-8") as training_file:
        for line in training_file:
            record = json.loads(line)
            if record.get("level") == "level_4":
                records.append({"question": record["question"]})
    destination.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return destination


def _previous_experiment_question_files(
    previous_run,
    final_holdout,
    previous_eval_root=Path("eval/curriculum/phase3_1"),
    previous_data_root=Path("data/curriculum/phase3_1"),
):
    paths = []
    final_holdout = Path(final_holdout).resolve()
    if not final_holdout.is_file():
        raise FileNotFoundError(f"Reserved final holdout not found: {final_holdout}")
    paths.append(final_holdout)
    previous_run = Path(previous_run)
    previous_eval_root = Path(previous_eval_root)
    previous_data_root = Path(previous_data_root)
    for seed_dir in sorted(previous_run.glob("seed_*")):
        level4_dir = previous_eval_root / seed_dir.name / "level_4"
        for split_name in ("eval_id.jsonl", "eval_ood.jsonl"):
            path = level4_dir / split_name
            if path.is_file():
                paths.append(path.resolve())
        training_path = (
            previous_data_root / seed_dir.name / "feedback" / "level_4"
            / "verified.jsonl"
        )
        if training_path.is_file():
            paths.append(training_path.resolve())
    return paths


def run_experiment(
    output_root=Path("runs/curriculum/phase3_1_supervised"),
    data_root=Path("data/curriculum/phase3_1_supervised"),
    eval_root=Path("eval/curriculum/phase3_1_supervised"),
    previous_run=Path("runs/curriculum/phase3_1"),
    final_holdout=Path("eval/eval_final.jsonl"),
    previous_eval_root=Path("eval/curriculum/phase3_1"),
    previous_data_root=Path("data/curriculum/phase3_1"),
):
    output_root = Path(output_root).resolve()
    data_root = Path(data_root).resolve()
    eval_root = Path(eval_root).resolve()
    previous_run = Path(previous_run).resolve()
    final_holdout = Path(final_holdout).resolve()
    previous_eval_root = Path(previous_eval_root).resolve()
    previous_data_root = Path(previous_data_root).resolve()
    if output_root.exists() or data_root.exists() or eval_root.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing supervised curriculum run or dataset"
        )
    previous_protocol = previous_run / "protocol.json"
    if not previous_protocol.is_file():
        raise FileNotFoundError(f"Previous run protocol not found: {previous_protocol}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("The registered MPS training backend is unavailable")

    reserved_files = _previous_experiment_question_files(
        previous_run,
        final_holdout,
        previous_eval_root,
        previous_data_root,
    )
    protocol = {
        "experiment": "Phase 3.1b supervised curriculum diagnostic",
        "model_seeds": MODEL_SEEDS,
        "data_seeds": (1704, 1705, 1706),
        "steps_per_stage": STEPS_PER_STAGE,
        "stages": list(CURRICULUM_LEVELS),
        "model_config": MODEL_CONFIG,
        "batch_size": BATCH_SIZE,
        "block_size": BLOCK_SIZE,
        "learning_rate": LEARNING_RATE,
        "warmup_steps": 100,
        "validation": {
            "interval_steps": EVAL_INTERVAL,
            "batches_per_evaluation": EVAL_ITERS,
            "checkpoint_interval_steps": 750,
            "logging_interval_steps": 750,
        },
        "training_method": (
            "Supervised training on every generated record's AST-verified "
            "gold solution and answer at each cumulative curriculum stage; "
            "no model-generated feedback is used."
        ),
        "training_device": "mps",
        "evaluation_device": "cpu",
        "development": "Fresh level-4 ID/OOD development sets; no final holdout scoring.",
        "positive_evidence_rule": (
            "Exploratory: report per-seed results; do not claim a confirmatory "
            "comparison with the earlier verifier-feedback run."
        ),
        "prior_run_protocol_sha256": _sha256(previous_protocol),
        "source_sha256": _source_hashes() | {
            "run_supervised_curriculum.py": _sha256(Path(__file__).resolve())
        },
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "final_holdout_included": False,
    }
    _write_json(output_root / "protocol.json", protocol)

    seed_results = []
    with tempfile.TemporaryDirectory(
        prefix="phase3_1b_eval_guard_"
    ) as guard_temp:
        guard_dir = Path(guard_temp)
        next_guard_index = 0
        for path in reserved_files:
            _add_guard_file(guard_dir, path, next_guard_index)
            next_guard_index += 1

        for model_seed, data_seed in zip(MODEL_SEEDS, protocol["data_seeds"]):
            seed_name = f"seed_{model_seed}"
            seed_data = data_root / seed_name
            seed_eval = eval_root / seed_name
            generated = generate_curriculum(
                output_dir=seed_data,
                eval_dir=seed_eval,
                reserved_eval_dir=guard_dir,
                train_per_operation=20,
                eval_per_operation=10,
                milestone_train_per_operation=1000,
                milestone_eval_per_operation=500,
                seed=data_seed,
            )

            for split in ("eval_id", "eval_ood"):
                _add_guard_file(
                    guard_dir,
                    generated["level_4"][split],
                    next_guard_index,
                )
                next_guard_index += 1

            previous_checkpoint = None
            stage_runs = {}
            for stage_index, level in enumerate(CURRICULUM_LEVELS, start=1):
                checkpoint = output_root / seed_name / f"{level}.pt"
                training_path = generated[level]["train"]
                _run_stage(
                    model_seed,
                    stage_index - 1,
                    training_path.parent,
                    checkpoint,
                    guard_dir,
                    previous_checkpoint=previous_checkpoint,
                )
                stage_runs[level] = {
                    "training_record_count": len(_read_split(training_path)),
                    "training_data_sha256": _sha256(training_path),
                    "checkpoint_sha256": _sha256(checkpoint),
                }
                previous_checkpoint = checkpoint

            model_metrics, baseline_metrics = _evaluate_seed(
                previous_checkpoint,
                _read_split(generated["level_4"]["train"]),
                generated["level_4"]["eval_id"].parent,
            )
            seed_result = {
                "seed": model_seed,
                "data_seed": data_seed,
                "checkpoint": str(previous_checkpoint),
                "checkpoint_sha256": _sha256(previous_checkpoint),
                "training_data_sha256": _sha256(generated["level_4"]["train"]),
                "evaluation_data_sha256": {
                    split: _sha256(generated["level_4"][split])
                    for split in ("eval_id", "eval_ood")
                },
                "stage_runs": stage_runs,
                "model": model_metrics,
                "baselines": baseline_metrics,
            }
            seed_results.append(seed_result)
            _write_json(output_root / seed_name / "results.json", seed_result)
            _add_level4_training_questions(
                guard_dir,
                generated["level_4"]["train"],
                next_guard_index,
            )
            next_guard_index += 1

    summary = {
        "protocol": protocol,
        "seed_results": seed_results,
        "mean_accuracy": {},
        "sample_std_accuracy": {},
        "final_holdout_included": False,
    }
    for split_name in ("eval_id", "eval_ood"):
        accuracies = [
            result["model"][split_name]["exact_match_accuracy"]
            for result in seed_results
        ]
        mean = sum(accuracies) / len(accuracies)
        summary["mean_accuracy"][split_name] = mean
        summary["sample_std_accuracy"][split_name] = (
            sum((accuracy - mean) ** 2 for accuracy in accuracies)
            / (len(accuracies) - 1)
        ) ** 0.5
    _write_json(output_root / "results.json", summary)
    print(
        "Phase 3.1b supervised diagnostic complete; "
        f"mean ID={summary['mean_accuracy']['eval_id']:.4f}, "
        f"mean OOD={summary['mean_accuracy']['eval_ood']:.4f}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run the fresh three-seed supervised curriculum diagnostic."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/curriculum/phase3_1_supervised"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/curriculum/phase3_1_supervised"),
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=Path("eval/curriculum/phase3_1_supervised"),
    )
    parser.add_argument(
        "--previous-run",
        type=Path,
        default=Path("runs/curriculum/phase3_1"),
    )
    parser.add_argument("--final-holdout", type=Path, default=Path("eval/eval_final.jsonl"))
    parser.add_argument(
        "--previous-eval-root",
        type=Path,
        default=Path("eval/curriculum/phase3_1"),
    )
    parser.add_argument(
        "--previous-data-root",
        type=Path,
        default=Path("data/curriculum/phase3_1"),
    )
    args = parser.parse_args()
    run_experiment(
        output_root=args.output_root,
        data_root=args.data_root,
        eval_root=args.eval_root,
        previous_run=args.previous_run,
        final_holdout=args.final_holdout,
        previous_eval_root=args.previous_eval_root,
        previous_data_root=args.previous_data_root,
    )


if __name__ == "__main__":
    main()
