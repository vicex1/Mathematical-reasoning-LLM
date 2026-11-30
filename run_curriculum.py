import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from baselines import evaluate_baselines
from curriculum import CURRICULUM_LEVELS, generate_curriculum
from evaluate import evaluate_records
from model import load_checkpoint
from train import _read_jsonl_records

MODEL_SEEDS = (11, 23, 37)
DATA_SEEDS = (1701, 1702, 1703)
STEPS_PER_STAGE = 7500
BATCH_SIZE = 16
BLOCK_SIZE = 256
LEARNING_RATE = 3e-4
WARMUP_STEPS = 100
EVAL_INTERVAL = 300
EVAL_ITERS = 5
MODEL_CONFIG = {
    "n_embd": 128,
    "n_head": 4,
    "n_layer": 1,
    "dropout": 0.1,
    "position_encoding": "learned_absolute",
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _run(command):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=Path(__file__).resolve().parent, check=True)


def _read_split(path):
    return _read_jsonl_records(path, {"op", "question", "answer"})


def seed_meets_criterion(model_metrics, baseline_metrics):
    for split_name in ("eval_id", "eval_ood"):
        model_lower = model_metrics[split_name]["exact_match_ci95"][0]
        learning_baseline_upper = max(
            baseline_metrics[split_name][name]["exact_match_ci95"][1]
            for name in ("lookup_table", "character_5gram")
        )
        if model_lower <= learning_baseline_upper:
            return False
    return True


def _run_stage(
    seed,
    stage_index,
    training_dir,
    checkpoint,
    eval_dir,
    previous_checkpoint=None,
):
    command = [
        sys.executable,
        "train.py",
        "--steps", str(STEPS_PER_STAGE),
        "--batch-size", str(BATCH_SIZE),
        "--block-size", str(BLOCK_SIZE),
        "--checkpoint-interval", "750",
        "--lr", str(LEARNING_RATE),
        "--eval-interval", str(EVAL_INTERVAL),
        "--eval-iters", str(EVAL_ITERS),
        "--log-interval", "750",
        "--warmup-steps", str(WARMUP_STEPS),
        "--seed", str(seed + stage_index),
        "--n-embd", str(MODEL_CONFIG["n_embd"]),
        "--n-head", str(MODEL_CONFIG["n_head"]),
        "--n-layer", str(MODEL_CONFIG["n_layer"]),
        "--dropout", str(MODEL_CONFIG["dropout"]),
        "--position-encoding", str(MODEL_CONFIG["position_encoding"]),
        "--data-dir", "data",
        "--train-jsonl-dir", str(training_dir),
        "--eval-dir", str(eval_dir),
        "--data-format", "plain",
        "--checkpoint", str(checkpoint),
        "--device", "mps",
        "--cpu-threads", "1",
    ]
    if previous_checkpoint is not None:
        command.extend(("--init-checkpoint", str(previous_checkpoint)))
    _run(command)


def _run_feedback(seed, level, checkpoint, source, output, eval_dir):
    _run([
        sys.executable,
        "verifier_feedback.py",
        "--checkpoint", str(checkpoint),
        "--input", str(source),
        "--output", str(output),
        "--eval-dir", str(eval_dir),
        "--max-attempts", "5",
        "--temperature", "0.8",
        "--max-new-tokens", "160",
        "--batch-size", str(BATCH_SIZE),
        "--seed", str(seed + level),
        "--device", "mps",
    ])
    accepted = _read_jsonl_records(output, {"question", "answer"})
    if len(accepted) < 2:
        raise RuntimeError(
            f"{level}: only {len(accepted)} verified answers were collected; "
            "at least two are required to create a training/validation split"
        )
    return accepted


def _evaluate_seed(checkpoint, training_records, eval_dir):
    model, tokenizer, device = load_checkpoint(checkpoint, device="cpu")
    metrics = {}
    baseline_metrics = {}
    for split_name in ("eval_id", "eval_ood"):
        records = _read_split(Path(eval_dir) / f"{split_name}.jsonl")
        metrics[split_name] = evaluate_records(
            model, tokenizer, device, records, max_new_tokens=160, batch_size=16
        )
        baseline_metrics[split_name] = evaluate_baselines(
            training_records, records, max_new_tokens=160
        )
    return metrics, baseline_metrics


def _source_hashes():
    return {
        filename: _sha256(Path(__file__).resolve().parent / filename)
        for filename in (
            "run_curriculum.py",
            "curriculum.py",
            "verifier_feedback.py",
            "train.py",
            "model.py",
            "evaluate.py",
            "baselines.py",
            "math_solver.py",
            "data_format.py",
        )
    }


def _load_completed_results(output_root):
    protocol_path = Path(output_root) / "protocol.json"
    if not protocol_path.is_file():
        raise FileNotFoundError("Continuation requires an existing run protocol")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (
        protocol.get("model_seeds") != list(MODEL_SEEDS)
        or protocol.get("data_seeds") != list(DATA_SEEDS)
        or protocol.get("final_holdout_included") is not False
    ):
        raise ValueError("Existing run protocol does not match this experiment")
    completed_results = {}
    for model_seed in MODEL_SEEDS:
        result_path = Path(output_root) / f"seed_{model_seed}" / "results.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("seed") != model_seed:
                raise ValueError(f"Unexpected seed result in {result_path}")
            completed_results[model_seed] = result
    if len(completed_results) == len(MODEL_SEEDS):
        raise ValueError("There are no missing seeds to continue")
    return protocol, completed_results


def run_experiment(
    output_root=Path("runs/curriculum/phase3_1"),
    data_root=Path("data/curriculum/phase3_1"),
    eval_root=Path("eval/curriculum/phase3_1"),
    eval_guard=Path("eval"),
    continue_missing_seeds=False,
):
    output_root = Path(output_root).resolve()
    data_root = Path(data_root).resolve()
    eval_root = Path(eval_root).resolve()
    eval_guard = Path(eval_guard).resolve()
    protocol_path = output_root / "protocol.json"
    completed_results = {}
    continuation = None
    if continue_missing_seeds:
        if not output_root.is_dir():
            raise FileNotFoundError(
                "--continue-missing-seeds requires an existing run protocol"
            )
        if not data_root.is_dir() or not eval_root.is_dir():
            raise FileNotFoundError(
                "--continue-missing-seeds requires the original data and eval roots"
            )
        protocol, completed_results = _load_completed_results(output_root)
        archived_eval = (
            output_root.parent / "phase3_1_attempt1_pretraining_failure" / "eval"
        )
        continuation = {
            "reason": (
                "Continue missing seeds after the initial data-generation attempt "
                "failed before training; its unscored evaluation files are excluded "
                "from this continuation's reservation guard."
            ),
            "completed_seed_results_preserved": sorted(completed_results),
            "protocol_sha256": _sha256(protocol_path),
            "source_sha256": _source_hashes(),
            "excluded_unscored_setup_eval_files": {
                str(path.relative_to(archived_eval)): _sha256(path)
                for path in sorted(archived_eval.rglob("eval*.jsonl"))
            } if archived_eval.exists() else {},
        }
        _write_json(output_root / "continuation.json", continuation)
    elif output_root.exists() or data_root.exists() or eval_root.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing Phase 3 run, data, or evaluation directory"
        )
    if not torch.backends.mps.is_available():
        raise RuntimeError("The preregistered MPS training backend is unavailable")

    if not continue_missing_seeds:
        protocol = {
            "model_seeds": MODEL_SEEDS,
            "data_seeds": DATA_SEEDS,
            "steps_per_stage": STEPS_PER_STAGE,
            "stages": list(CURRICULUM_LEVELS),
            "model_config": MODEL_CONFIG,
            "batch_size": BATCH_SIZE,
            "block_size": BLOCK_SIZE,
            "learning_rate": LEARNING_RATE,
            "warmup_steps": WARMUP_STEPS,
            "validation": {
                "interval_steps": EVAL_INTERVAL,
                "batches_per_evaluation": EVAL_ITERS,
                "checkpoint_interval_steps": 750,
                "logging_interval_steps": 750,
            },
            "feedback": {
                "max_attempts": 5,
                "temperature": 0.8,
                "max_new_tokens": 160,
            },
            "generation_max_new_tokens": 160,
            "training_seed_rule": "model seed + zero-based stage index",
            "feedback_seed_rule": "model seed + one-based stage number",
            "training_device": "mps",
            "evaluation_device": "cpu",
            "reserved_eval_files": {
                str(path.relative_to(eval_guard)): _sha256(path)
                for path in sorted(eval_guard.rglob("eval*.jsonl"))
            } if eval_guard.exists() else {},
            "source_sha256": _source_hashes(),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "comparison": (
                "Model lower 95% Wilson bound must exceed both learning-baseline "
                "upper bounds on ID and OOD for at least two of three seeds."
            ),
            "final_holdout_included": False,
        }
        _write_json(protocol_path, protocol)

    seed_results = [
        completed_results[model_seed]
        for model_seed in MODEL_SEEDS
        if model_seed in completed_results
    ]
    for model_seed, data_seed in zip(MODEL_SEEDS, DATA_SEEDS):
        if model_seed in completed_results:
            continue
        seed_name = f"seed_{model_seed}"
        seed_data = data_root / seed_name
        seed_eval = eval_root / seed_name
        seed_output = output_root / seed_name
        if seed_data.exists() or seed_eval.exists() or seed_output.exists():
            raise FileExistsError(
                f"Refusing to overwrite incomplete artifacts for {seed_name}; "
                "archive them before continuing"
            )
        generated = generate_curriculum(
            output_dir=seed_data,
            eval_dir=seed_eval,
            reserved_eval_dir=eval_guard,
            seed=data_seed,
        )
        previous_checkpoint = None
        final_training_records = None
        stage_acceptance = {}
        stage_runs = {}
        for stage_index, level in enumerate(CURRICULUM_LEVELS, start=1):
            checkpoint = output_root / seed_name / f"{level}.pt"
            if stage_index == 1:
                training_dir = generated[level]["train"].parent
            else:
                source = generated[level]["train"]
                feedback_dir = seed_data / "feedback" / level
                feedback_path = feedback_dir / "verified.jsonl"
                final_training_records = _run_feedback(
                    model_seed,
                    stage_index,
                    previous_checkpoint,
                    source,
                    feedback_path,
                    eval_guard,
                )
                stage_acceptance[level] = {
                    "accepted": len(final_training_records),
                    "attempts_used_mean": sum(
                        record["attempts_used"] for record in final_training_records
                    ) / len(final_training_records),
                    "source_count": len(_read_split(source)),
                    "verified_data_sha256": _sha256(feedback_path),
                }
                training_dir = feedback_dir

            _run_stage(
                model_seed,
                stage_index - 1,
                training_dir,
                checkpoint,
                eval_guard,
                previous_checkpoint=previous_checkpoint,
            )
            previous_checkpoint = checkpoint
            training_path = (
                generated[level]["train"]
                if stage_index == 1
                else feedback_path
            )
            stage_runs[level] = {
                "training_record_count": len(_read_split(training_path)),
                "training_data_sha256": _sha256(training_path),
                "checkpoint_sha256": _sha256(checkpoint),
            }

        if final_training_records is None:
            raise RuntimeError("Level 4 did not produce verifier-accepted training data")
        level4_eval_dir = seed_eval / "level_4"
        model_metrics, baseline_metrics = _evaluate_seed(
            previous_checkpoint, final_training_records, level4_eval_dir
        )
        seed_result = {
            "seed": model_seed,
            "data_seed": data_seed,
            "checkpoint": str(previous_checkpoint),
            "checkpoint_sha256": _sha256(previous_checkpoint),
            "training_data_sha256": _sha256(
                seed_data / "feedback" / "level_4" / "verified.jsonl"
            ),
            "evaluation_data_sha256": {
                split: _sha256(level4_eval_dir / f"{split}.jsonl")
                for split in ("eval_id", "eval_ood")
            },
            "stage_acceptance": stage_acceptance,
            "stage_runs": stage_runs,
            "model": model_metrics,
            "baselines": baseline_metrics,
            "meets_criterion": seed_meets_criterion(
                model_metrics, baseline_metrics
            ),
        }
        seed_results.append(seed_result)
        _write_json(output_root / seed_name / "results.json", seed_result)

    criterion_seeds = sum(result["meets_criterion"] for result in seed_results)
    summary = {
        "protocol": protocol,
        "seed_results": seed_results,
        "seeds_meeting_criterion": criterion_seeds,
        "positive_evidence": criterion_seeds >= 2,
        "mean_accuracy": {},
        "sample_std_accuracy": {},
    }
    if continuation is not None:
        summary["continuation"] = continuation
    for split_name in ("eval_id", "eval_ood"):
        accuracies = [
            result["model"][split_name]["exact_match_accuracy"]
            for result in seed_results
        ]
        mean = sum(accuracies) / len(accuracies)
        summary["mean_accuracy"][split_name] = mean
        summary["sample_std_accuracy"][split_name] = math.sqrt(
            sum((accuracy - mean) ** 2 for accuracy in accuracies)
            / (len(accuracies) - 1)
        )
    _write_json(output_root / "results.json", summary)
    print(
        f"Phase 3.1 result: {criterion_seeds}/3 seeds met the preregistered "
        f"criterion; positive evidence={summary['positive_evidence']}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run the preregistered three-seed Phase 3.1 curriculum experiment."
    )
    parser.add_argument("--output-root", type=Path, default=Path("runs/curriculum/phase3_1"))
    parser.add_argument("--data-root", type=Path, default=Path("data/curriculum/phase3_1"))
    parser.add_argument("--eval-root", type=Path, default=Path("eval/curriculum/phase3_1"))
    parser.add_argument("--eval-guard", type=Path, default=Path("eval"))
    parser.add_argument(
        "--continue-missing-seeds",
        action="store_true",
        help="Continue an existing run without overwriting completed seed results",
    )
    args = parser.parse_args()
    run_experiment(
        output_root=args.output_root,
        data_root=args.data_root,
        eval_root=args.eval_root,
        eval_guard=args.eval_guard,
        continue_missing_seeds=args.continue_missing_seeds,
    )


if __name__ == "__main__":
    main()
