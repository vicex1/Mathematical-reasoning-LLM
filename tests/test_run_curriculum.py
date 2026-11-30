import json

import pytest

from run_curriculum import (
    DATA_SEEDS,
    MODEL_SEEDS,
    _load_completed_results,
    seed_meets_criterion,
)


def _metrics(lower, upper):
    return {
        split: {"exact_match_ci95": (lower, upper)}
        for split in ("eval_id", "eval_ood")
    }


def test_seed_criterion_requires_model_lower_bound_to_beat_both_baselines():
    model = _metrics(0.31, 0.45)
    baselines = {
        split: {
            "lookup_table": {"exact_match_ci95": (0.0, 0.1)},
            "character_5gram": {"exact_match_ci95": (0.0, 0.3)},
        }
        for split in ("eval_id", "eval_ood")
    }

    assert seed_meets_criterion(model, baselines)

    baselines["eval_ood"]["character_5gram"]["exact_match_ci95"] = (0.2, 0.31)
    assert not seed_meets_criterion(model, baselines)


def test_continuation_loads_only_matching_completed_seed_results(tmp_path):
    protocol = {
        "model_seeds": list(MODEL_SEEDS),
        "data_seeds": list(DATA_SEEDS),
        "final_holdout_included": False,
    }
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    for seed in MODEL_SEEDS[:2]:
        seed_dir = tmp_path / f"seed_{seed}"
        seed_dir.mkdir()
        (seed_dir / "results.json").write_text(json.dumps({"seed": seed}))

    loaded_protocol, completed = _load_completed_results(tmp_path)

    assert loaded_protocol == protocol
    assert set(completed) == set(MODEL_SEEDS[:2])
    assert completed[MODEL_SEEDS[1]]["seed"] == MODEL_SEEDS[1]


def test_continuation_rejects_mismatched_protocol(tmp_path):
    (tmp_path / "protocol.json").write_text(
        json.dumps({"model_seeds": [1], "data_seeds": [2]})
    )

    with pytest.raises(ValueError, match="does not match"):
        _load_completed_results(tmp_path)
