import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from generate_data import OPS, generate_dataset
from model import EOS, CharTokenizer, complete, load_checkpoint
from train import sample_batch

ROOT = Path(__file__).resolve().parents[1]


def independent_answer(question):
    match = re.fullmatch(r"What is (\d+) \+ (\d+)\?", question)
    if match:
        return int(match[1]) + int(match[2])

    match = re.fullmatch(r"What is (\d+) - (\d+)\?", question)
    if match:
        return int(match[1]) - int(match[2])

    match = re.fullmatch(r"What is (\d+) \* (\d+)\?", question)
    if match:
        return int(match[1]) * int(match[2])

    match = re.fullmatch(r"Solve for x: x \+ (\d+) = (\d+)\.", question)
    if match:
        return int(match[2]) - int(match[1])

    raise AssertionError(f"Unrecognized generated question: {question}")


def test_tokenizer_round_trip():
    text = "User: 7 + 5 = 12" + EOS
    tokenizer = CharTokenizer(text=text)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_generated_answers_are_independently_verified_and_splits_disjoint(tmp_path):
    train_path, eval_id_path, eval_ood_path = generate_dataset(
        tmp_path / "data",
        train_per_op=8,
        eval_per_op=4,
        seed=41,
        eval_dir=tmp_path / "eval",
        output_format="txt",
    )
    train_records = train_path.read_text(encoding="utf-8").strip().split("\n\n")
    eval_records = [
        json.loads(line)
        for path in (eval_id_path, eval_ood_path)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]

    train_questions = set()
    for record in train_records:
        match = re.fullmatch(
            r"User: (.+)\nAssistant: .+ Answer: (-?\d+)\x04", record, re.DOTALL
        )
        assert match, record
        question, answer = match.groups()
        train_questions.add(question)
        assert int(answer) == independent_answer(question)

    eval_questions = set()
    for record in eval_records:
        eval_questions.add(record["question"])
        assert record["answer"] == independent_answer(record["question"])
        assert record["op"] in OPS

    assert train_questions.isdisjoint(eval_questions)
    assert len(eval_questions) == len(eval_records)


class ScriptedModel(torch.nn.Module):
    def __init__(self, vocab_size, token_ids):
        super().__init__()
        self.block_size = 128
        self.vocab_size = vocab_size
        self.token_ids = token_ids
        self.calls = 0

    def forward(self, idx):
        logits = torch.full(
            (*idx.shape, self.vocab_size), -100.0, device=idx.device
        )
        token_id = self.token_ids[min(self.calls, len(self.token_ids) - 1)]
        logits[:, -1, token_id] = 100.0
        self.calls += 1
        return logits, None


def test_complete_stops_at_eos():
    prompt = "User: 1 + 1?\nAssistant:"
    continuation = " Answer: 2"
    vocab = sorted(set(prompt + continuation + "ignored" + EOS))
    tokenizer = CharTokenizer(vocab=vocab)
    desired_ids = tokenizer.encode(continuation + EOS + "ignored")
    model = ScriptedModel(tokenizer.vocab_size, desired_ids)

    result = complete(model, tokenizer, "cpu", prompt, max_new_tokens=100)

    assert result == continuation
    assert model.calls == len(continuation) + 1


def test_batch_sampler_stays_in_bounds_at_minimum_source_length():
    block_size = 8
    source = torch.arange(block_size + 1)

    x, y = sample_batch(source, block_size, batch_size=16)

    assert x.shape == y.shape == (16, block_size)
    assert torch.equal(x, source[:-1].expand(16, -1))
    assert torch.equal(y, source[1:].expand(16, -1))


@pytest.mark.parametrize(
    "position_encoding", ["learned_absolute", "rotary"]
)
def test_cpu_training_smoke_saves_checkpoint_and_full_config(
    tmp_path, position_encoding
):
    data_dir = tmp_path / "data"
    checkpoint = tmp_path / "checkpoints" / "smoke.pt"
    generate_dataset(
        data_dir,
        train_per_op=8,
        eval_per_op=2,
        seed=7,
        eval_dir=tmp_path / "eval",
        output_format="both",
    )
    env = os.environ | {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPATH": str(ROOT),
    }

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "train.py"),
            "--steps", "50",
            "--batch-size", "2",
            "--block-size", "128",
            "--eval-interval", "50",
            "--eval-iters", "1",
            "--seed", "7",
            "--n-embd", "16",
            "--n-head", "2",
            "--n-layer", "1",
            "--position-encoding", position_encoding,
            "--data-dir", str(data_dir),
            "--train-jsonl-dir", str(data_dir / "train_json"),
            "--checkpoint", str(checkpoint),
            "--device", "cpu",
            "--cpu-threads", "1",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Progress: 50/50 steps" in result.stdout
    assert checkpoint.is_file()
    config_path = checkpoint.with_suffix(".json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["seed"] == 7
    assert config["steps"] == 50
    assert config["model"]["position_encoding"] == position_encoding
    assert config["best_validation_loss"] > 0
    assert 0 <= config["best_step"] <= 50
    model, tokenizer, device = load_checkpoint(checkpoint, device="cpu")
    assert device == "cpu"
    assert tokenizer.vocab_size > 0
    assert not model.training


def test_resumed_training_matches_uninterrupted_cpu_run(tmp_path):
    data_dir = tmp_path / "data"
    generate_dataset(
        data_dir, train_per_op=8, eval_per_op=2, seed=7,
        eval_dir=tmp_path / "eval",
    )
    env = os.environ | {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPATH": str(ROOT),
    }

    def run(checkpoint, steps, resume=False):
        command = [
            sys.executable, str(ROOT / "train.py"),
            "--steps", str(steps), "--batch-size", "2",
            "--block-size", "128", "--eval-interval", "3",
            "--eval-iters", "2", "--seed", "11",
            "--warmup-steps", "2", "--n-embd", "16",
            "--n-head", "2", "--n-layer", "1",
            "--data-dir", str(data_dir),
            "--train-jsonl-dir", str(data_dir / "train_json"),
            "--checkpoint", str(checkpoint), "--device", "cpu",
            "--cpu-threads", "1",
        ]
        if resume:
            command.append("--resume")
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=60, env=env
        )
        assert result.returncode == 0, result.stdout + result.stderr

    resumed_path = tmp_path / "resumed.pt"
    full_path = tmp_path / "full.pt"
    repeated_path = tmp_path / "repeated.pt"
    run(resumed_path, 6)
    run(resumed_path, 12, resume=True)
    run(full_path, 12)
    run(repeated_path, 12)

    resumed = torch.load(resumed_path, map_location="cpu", weights_only=False)
    full = torch.load(full_path, map_location="cpu", weights_only=False)
    repeated = torch.load(
        repeated_path, map_location="cpu", weights_only=False
    )
    resumed_state = resumed["training_state"]
    full_state = full["training_state"]
    repeated_state = repeated["training_state"]
    assert resumed_state["next_step"] == full_state["next_step"] == 12
    assert resumed_state["last_loss"].item() == full_state["last_loss"].item()
    assert repeated["best_validation_loss"] == full["best_validation_loss"]
    assert repeated_state["loss_curve"] == full_state["loss_curve"]
    assert repeated_state["last_loss"].item() == full_state["last_loss"].item()
    for key, tensor in full_state["model"].items():
        assert torch.equal(resumed_state["model"][key], tensor), key
        assert torch.equal(repeated_state["model"][key], tensor), key
