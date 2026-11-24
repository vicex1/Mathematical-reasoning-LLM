import json

import pytest

from data_format import render
from train import check_eval_leaks, load_training_sources, split_records


def test_invalid_jsonl_reports_file_and_line(tmp_path):
    train_dir = tmp_path / "train_json"
    train_dir.mkdir()
    path = train_dir / "records.jsonl"
    path.write_text('{"question":"Q","solution":"S","answer":1}\nnot-json\n')

    with pytest.raises(SystemExit, match=r"records\.jsonl:2: invalid JSON"):
        load_training_sources(tmp_path / "data", train_dir)


def test_training_question_in_eval_is_rejected(tmp_path):
    train_dir = tmp_path / "train_json"
    train_dir.mkdir()
    record = {"question": "What is 1 + 1?", "solution": "Add.", "answer": 2}
    (train_dir / "records.jsonl").write_text(json.dumps(record) + "\n")
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "eval_id.jsonl").write_text(json.dumps(record) + "\n")
    sources = load_training_sources(tmp_path / "data", train_dir)

    with pytest.raises(SystemExit, match="also appears in evaluation data"):
        check_eval_leaks(sources, eval_dir)


def test_validation_records_are_never_kept_in_train_across_formats(tmp_path):
    records = [
        {
            "question": f"What is {number} + 1?",
            "solution": f"Add: {number} + 1.",
            "answer": number + 1,
        }
        for number in range(30)
    ]
    rendered = [(render(record), record["question"]) for record in records]
    sources = [
        (tmp_path / "examples.txt", rendered),
        (tmp_path / "examples.jsonl", rendered),
    ]

    train_records, val_records = split_records(sources, seed=3)

    train_questions = {question for _, question in train_records}
    val_questions = {question for _, question in val_records}
    assert len(val_questions) == 3
    assert train_questions.isdisjoint(val_questions)
