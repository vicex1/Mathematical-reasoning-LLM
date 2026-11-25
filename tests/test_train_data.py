import json

import pytest
import torch

from data_format import render
from train import (
    canonical_question,
    check_eval_leaks,
    encode_masked_records,
    load_training_sources,
    sample_batch,
    encode_examples,
    sample_aligned_batch,
    scheduled_learning_rate,
    split_records,
)
from model import CharTokenizer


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


def test_commutative_question_in_eval_is_rejected_canonically(tmp_path):
    train_dir = tmp_path / "train_json"
    train_dir.mkdir()
    training = {"question": "What is 3 + 5?", "solution": "Add.", "answer": 8}
    (train_dir / "records.jsonl").write_text(json.dumps(training) + "\n")
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    heldout = {"question": "What is 5 + 3?"}
    (eval_dir / "eval_id.jsonl").write_text(json.dumps(heldout) + "\n")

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


def test_loss_mask_covers_only_the_assistant_response():
    record = {
        "question": "What is 1 + 1?",
        "solution": "Add the numbers.",
        "answer": 2,
    }
    text = render(record)
    tokenizer = CharTokenizer(text=text)
    ids, mask = encode_masked_records([(text, record["question"])], tokenizer)
    first_response_char = text.index("\nAssistant:") + len("\nAssistant:")

    assert not mask[:first_response_char].any()
    assert mask[first_response_char:].all()
    _, _, target_mask = sample_batch(
        ids, len(ids) - 1, batch_size=1, loss_mask=mask
    )
    assert target_mask[0].tolist() == mask[1:].tolist()


def test_learning_rate_warms_up_then_cosine_decays():
    assert scheduled_learning_rate(0, 40, 1.0, 4) == 0.25
    assert scheduled_learning_rate(3, 40, 1.0, 4) == 1.0
    assert scheduled_learning_rate(39, 40, 1.0, 4) == 1.0


def test_canonical_question_catches_commutative_and_whitespace_duplicates():
    assert canonical_question("What is 3 + 5?") == canonical_question(" What is  5 + 3? ")
    assert canonical_question("What is 3 * 5?") == canonical_question("What is 5 * 3?")


def test_aligned_sampler_pads_complete_examples_and_masks_padding():
    tokenizer = CharTokenizer(text="User: 1 + 1?\nAssistant: 2\x04")
    text = "User: 1 + 1?\nAssistant: 2\x04"
    examples = encode_examples([(text, "What is 1 + 1?")], tokenizer)
    x, y, mask = sample_aligned_batch(examples, block_size=40, batch_size=2)
    assert x.shape == (2, 40)
    assert y.shape == (2, 40)
    assert mask.shape == (2, 40)
    assert mask.sum() > 0


def test_padded_targets_are_excluded_from_loss_mask():
    tokenizer = CharTokenizer(text="User: Q\nAssistant: A\x04")
    text = "User: Q\nAssistant: A\x04"
    ids, mask = encode_examples([(text, "Q")], tokenizer)[0]
    x, y, target_mask = sample_aligned_batch(
        [(ids, mask)], block_size=len(ids) + 5, batch_size=1
    )
    assert tokenizer.decode(x[0, :len(ids)].tolist()).startswith("User:")
    assert target_mask[0, len(ids) - 2]
    assert not target_mask[0, len(ids) - 1:].any()
    assert torch.equal(y[0, len(ids) - 1:], torch.zeros(6, dtype=torch.long))
