import json

import pytest

import verifier_feedback
from data_format import EOS, format_prompt, render
from verifier_feedback import (
    _assert_training_source,
    collect_verified_attempts,
    verify_attempt,
)


def test_feedback_accepts_only_exactly_verified_attempts():
    record = {
        "op": "add",
        "level": "level_1",
        "question": "What is 5 + 7?",
        "solution": "Add the numbers.",
        "answer": 12,
    }

    assert verify_attempt(record, "Answer: 13") is None
    assert verify_attempt(record, "No answer here") is None
    accepted = verify_attempt(record, "Working. Answer: 12")
    assert accepted["verified_response"] == "Answer: 12"
    assert render(accepted) == (
        f"{format_prompt(record['question'])} Answer: 12{EOS}"
    )


def test_feedback_rejects_bad_source_labels():
    record = {
        "question": "What is 5 + 7?",
        "answer": 13,
    }
    with pytest.raises(ValueError, match="disagrees"):
        verify_attempt(record, "Answer: 13")


def test_collector_retries_rejections_and_keeps_first_verified_attempt(monkeypatch):
    outputs = iter((["Answer: 11", "Answer: 8"], ["Answer: 12"]))
    monkeypatch.setattr(
        verifier_feedback, "complete_batch", lambda *args, **kwargs: next(outputs)
    )
    records = [
        {"op": "add", "question": "What is 5 + 7?", "answer": 12},
        {"op": "add", "question": "What is 3 + 5?", "answer": 8},
    ]

    accepted = collect_verified_attempts(
        object(), object(), "cpu", records, max_attempts=2
    )

    assert [record["answer"] for record in accepted] == [12, 8]
    assert [record["attempts_used"] for record in accepted] == [2, 1]


def test_training_source_cannot_include_evaluation_examples(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({
        "op": "add",
        "question": "What is 3 + 5?",
        "answer": 8,
    }) + "\n")
    final_set = tmp_path / "eval" / "nested" / "eval_final.jsonl"
    final_set.parent.mkdir(parents=True)
    final_set.write_text(json.dumps({"question": "What is 5 + 3?"}) + "\n")

    with pytest.raises(ValueError, match="evaluation data"):
        _assert_training_source(source, tmp_path / "eval")


def test_training_source_rejects_eval_path(tmp_path):
    source = tmp_path / "eval_id.jsonl"
    source.write_text("")

    with pytest.raises(ValueError, match="training data only"):
        _assert_training_source(source, tmp_path / "eval")
