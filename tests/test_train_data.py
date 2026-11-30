import json
import hashlib
import sys

import pytest
import torch

from data_format import render
from train import main as train_main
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
    _normalize_checkpoint_identity,
)
from model import CharTokenizer


def test_invalid_jsonl_reports_file_and_line(tmp_path):
    train_dir = tmp_path / "train_json"
    train_dir.mkdir()
    path = train_dir / "records.jsonl"
    path.write_text('{"question":"Q","solution":"S","answer":1}\nnot-json\n')

    with pytest.raises(SystemExit, match=r"records\.jsonl:2: invalid JSON"):
        load_training_sources(tmp_path / "data", train_dir)


def test_appledouble_training_sidecars_are_ignored(tmp_path):
    train_dir = tmp_path / "train_json"
    train_dir.mkdir()
    record = {"question": "What is 1 + 1?", "solution": "Add.", "answer": 2}
    (train_dir / "examples.jsonl").write_text(json.dumps(record) + "\n")
    (train_dir / "._examples.jsonl").write_bytes(b"AppleDouble metadata")

    sources = load_training_sources(tmp_path / "data", train_dir)

    assert [path.name for path, _ in sources] == ["examples.jsonl"]


@pytest.mark.parametrize("eval_filename", ["eval_id.jsonl", "eval_final.jsonl"])
def test_training_question_in_eval_is_rejected(tmp_path, eval_filename):
    train_dir = tmp_path / "train_json"
    train_dir.mkdir()
    record = {"question": "What is 1 + 1?", "solution": "Add.", "answer": 2}
    (train_dir / "records.jsonl").write_text(json.dumps(record) + "\n")
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / eval_filename).write_text(json.dumps(record) + "\n")
    sources = load_training_sources(tmp_path / "data", train_dir)

    with pytest.raises(SystemExit, match="also appears in evaluation data"):
        check_eval_leaks(sources, eval_dir)


def test_training_question_in_nested_eval_is_rejected(tmp_path):
    train_dir = tmp_path / "train_json"
    train_dir.mkdir()
    record = {"question": "What is 4 + 8?", "solution": "Add.", "answer": 12}
    (train_dir / "records.jsonl").write_text(json.dumps(record) + "\n")
    eval_dir = tmp_path / "eval"
    nested_eval = eval_dir / "curriculum" / "level_1"
    nested_eval.mkdir(parents=True)
    (nested_eval / "eval_id.jsonl").write_text(
        json.dumps({"question": "What is 8 + 4?"}) + "\n"
    )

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


def test_legacy_checkpoint_identity_defaults_to_learned_absolute_positions():
    identity = {"model_config": {"block_size": 128, "n_embd": 32}}

    normalized = _normalize_checkpoint_identity(identity)

    assert normalized["model_config"]["position_encoding"] == "learned_absolute"
    assert "position_encoding" not in identity["model_config"]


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


def test_training_run_persists_train_and_validation_loss_curve(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    train_dir = data_dir / "train_json"
    train_dir.mkdir(parents=True)
    records = [
        {"question": "What is 1 + 1?", "solution": "Add.", "answer": 2},
        {"question": "What is 1 + 2?", "solution": "Add.", "answer": 3},
    ]
    (train_dir / "examples.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    checkpoint = tmp_path / "model.pt"
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--steps", "1",
        "--batch-size", "1",
        "--block-size", "128",
        "--checkpoint-interval", "10",
        "--eval-interval", "1",
        "--eval-iters", "1",
        "--log-interval", "1",
        "--warmup-steps", "1",
        "--n-embd", "8",
        "--n-head", "2",
        "--n-layer", "1",
        "--dropout", "0",
        "--data-dir", str(data_dir),
        "--train-jsonl-dir", str(train_dir),
        "--eval-dir", str(eval_dir),
        "--checkpoint", str(checkpoint),
        "--device", "cpu",
        "--cpu-threads", "1",
    ])

    train_main()

    config = json.loads(checkpoint.with_suffix(".json").read_text())
    assert [point["step"] for point in config["loss_curve"]] == [0, 1]
    assert all(
        point["train"] > 0 and point["val"] > 0
        for point in config["loss_curve"]
    )
    best_curve_point = min(config["loss_curve"], key=lambda point: point["val"])
    assert config["best_step"] == best_curve_point["step"]
    assert config["best_validation_loss"] == best_curve_point["val"]


def test_curriculum_stage_can_warm_start_from_checkpoint(tmp_path, monkeypatch):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    first_data = tmp_path / "first_data"
    second_data = tmp_path / "second_data"
    first_train = first_data / "train_json"
    second_train = second_data / "train_json"
    first_train.mkdir(parents=True)
    second_train.mkdir(parents=True)
    datasets = (
        (
            first_train,
            [
                {"question": "What is 1 + 1?", "solution": "Add.", "answer": 2},
                {"question": "What is 1 + 2?", "solution": "Add.", "answer": 3},
            ],
        ),
        (
            second_train,
            [
                {"question": "What is 2 + 1?", "solution": "Add.", "answer": 3},
                {"question": "What is 2 + 2?", "solution": "Add.", "answer": 4},
            ],
        ),
    )
    for directory, records in datasets:
        (directory / "records.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    first_checkpoint = tmp_path / "first.pt"
    second_checkpoint = tmp_path / "second.pt"

    def run(checkpoint, data_dir, train_dir, init_checkpoint=None):
        argv = [
            "train.py",
            "--steps", "1",
            "--batch-size", "1",
            "--block-size", "128",
            "--checkpoint-interval", "10",
            "--eval-interval", "1",
            "--eval-iters", "1",
            "--log-interval", "1",
            "--warmup-steps", "1",
            "--n-embd", "8",
            "--n-head", "2",
            "--n-layer", "1",
            "--dropout", "0",
            "--data-dir", str(data_dir),
            "--train-jsonl-dir", str(train_dir),
            "--eval-dir", str(eval_dir),
            "--checkpoint", str(checkpoint),
            "--device", "cpu",
            "--cpu-threads", "1",
        ]
        if init_checkpoint is not None:
            argv.extend(("--init-checkpoint", str(init_checkpoint)))
        monkeypatch.setattr(sys, "argv", argv)
        train_main()

    run(first_checkpoint, first_data, first_train)
    run(second_checkpoint, second_data, second_train, first_checkpoint)

    first = torch.load(first_checkpoint, map_location="cpu", weights_only=True)
    second = torch.load(second_checkpoint, map_location="cpu", weights_only=True)
    assert first["vocab"] == second["vocab"]
    assert second["initial_checkpoint"] == {
        "path": str(first_checkpoint),
        "sha256": hashlib.sha256(first_checkpoint.read_bytes()).hexdigest(),
    }


def test_resume_and_curriculum_warm_start_are_mutually_exclusive(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--resume",
        "--init-checkpoint", str(tmp_path / "init.pt"),
    ])
    with pytest.raises(SystemExit, match="cannot be used together"):
        train_main()
