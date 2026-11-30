import json
import re

import pytest

from curriculum import ARITHMETIC_OPS, CURRICULUM_LEVELS, generate_curriculum
from data_format import canonical_question
from math_solver import calculate_expected_answer


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_curriculum_levels_are_cumulative_disjoint_and_reproducible(tmp_path):
    paths = generate_curriculum(
        output_dir=tmp_path / "data",
        eval_dir=tmp_path / "eval",
        reserved_eval_dir=tmp_path / "reserved",
        train_per_operation=5,
        eval_per_operation=3,
        milestone_train_per_operation=5,
        milestone_eval_per_operation=3,
        seed=1729,
    )
    repeated = generate_curriculum(
        output_dir=tmp_path / "repeat_data",
        eval_dir=tmp_path / "repeat_eval",
        reserved_eval_dir=tmp_path / "repeat_reserved",
        train_per_operation=5,
        eval_per_operation=3,
        milestone_train_per_operation=5,
        milestone_eval_per_operation=3,
        seed=1729,
    )
    previous_train = []
    all_training_questions = set()
    evaluation_questions = set()

    for level, (train_bounds, ood_bounds) in CURRICULUM_LEVELS.items():
        train = _read_jsonl(paths[level]["train"])
        eval_id = _read_jsonl(paths[level]["eval_id"])
        eval_ood = _read_jsonl(paths[level]["eval_ood"])
        repeated_train = _read_jsonl(repeated[level]["train"])
        assert train == repeated_train
        assert len(train) == 5 * len(ARITHMETIC_OPS) * (
            list(CURRICULUM_LEVELS).index(level) + 1
        )
        assert len(eval_id) == len(eval_ood) == 3 * len(ARITHMETIC_OPS)
        assert train[:len(previous_train)] == previous_train

        new_training = train[-5 * len(ARITHMETIC_OPS):]
        assert all_training_questions.isdisjoint(
            record["question"] for record in new_training
        )
        assert evaluation_questions.isdisjoint(
            record["question"] for record in new_training
        )
        all_training_questions.update(record["question"] for record in new_training)

        for records, bounds in ((new_training, train_bounds), (eval_id, train_bounds),
                                (eval_ood, ood_bounds)):
            for record in records:
                operands = [int(value) for value in re.findall(r"\d+", record["question"])]
                assert bounds[0] <= operands[0] <= bounds[1]
                if record["op"] == "mul_digit":
                    assert 0 <= operands[1] <= 9
                else:
                    assert bounds[0] <= operands[1] <= bounds[1]
                assert calculate_expected_answer(record["question"]) == record["answer"]
                assert record["op"] in ARITHMETIC_OPS

        for records in (eval_id, eval_ood):
            questions = {record["question"] for record in records}
            assert len(questions) == len(records)
            assert all_training_questions.isdisjoint(questions)
            assert evaluation_questions.isdisjoint(questions)
            evaluation_questions.update(questions)
        previous_train = train


def test_curriculum_generation_avoids_existing_reserved_questions(tmp_path):
    reserved_dir = tmp_path / "reserved" / "nested"
    reserved_dir.mkdir(parents=True)
    reserved_question = "What is 1 + 2?"
    (reserved_dir / "eval_final.jsonl").write_text(
        json.dumps({"question": reserved_question}) + "\n"
    )

    paths = generate_curriculum(
        output_dir=tmp_path / "data",
        eval_dir=tmp_path / "eval",
        reserved_eval_dir=tmp_path / "reserved",
        train_per_operation=2,
        eval_per_operation=1,
        milestone_train_per_operation=2,
        milestone_eval_per_operation=1,
        seed=1729,
    )

    generated_questions = {
        record["question"]
        for level_paths in paths.values()
        for path in level_paths.values()
        for record in _read_jsonl(path)
    }
    assert canonical_question(reserved_question) not in {
        canonical_question(question) for question in generated_questions
    }


def test_curriculum_requires_positive_sample_sizes(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        generate_curriculum(
            output_dir=tmp_path / "data",
            eval_dir=tmp_path / "eval",
            reserved_eval_dir=tmp_path / "reserved",
            train_per_operation=0,
            eval_per_operation=1,
            milestone_train_per_operation=1,
            milestone_eval_per_operation=1,
        )


def test_curriculum_rejects_impossible_unique_sample_request(tmp_path):
    with pytest.raises(ValueError, match="Could not generate"):
        generate_curriculum(
            output_dir=tmp_path / "data",
            eval_dir=tmp_path / "eval",
            reserved_eval_dir=tmp_path / "reserved",
            train_per_operation=60,
            eval_per_operation=1,
            milestone_train_per_operation=1,
            milestone_eval_per_operation=1,
        )
