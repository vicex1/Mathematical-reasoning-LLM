import json

from model import CharTokenizer, EOS
from evaluate import (
    evaluate_checkpoint,
    evaluate_records,
    summarize_predictions,
    wilson_interval,
)
from baselines import CharacterNgram, evaluate_baselines, lookup_predictions

import torch


def test_wilson_interval_is_bounded():
    low, high = wilson_interval(50, 100)
    assert 0.0 <= low <= high <= 1.0


class ScriptedModel(torch.nn.Module):
    def __init__(self, vocab_size, sequences):
        super().__init__()
        self.block_size = 128
        self.vocab_size = vocab_size
        self.sequences = sequences
        self.sequence_index = 0
        self.token_index = 0

    def forward(self, idx):
        logits = torch.full(
            (*idx.shape, self.vocab_size), -100.0, device=idx.device
        )
        token_id = self.sequences[self.sequence_index][self.token_index]
        logits[:, -1, token_id] = 100.0
        self.token_index += 1
        if token_id == self.sequences[self.sequence_index][-1]:
            self.sequence_index = (self.sequence_index + 1) % len(self.sequences)
            self.token_index = 0
        return logits, None


def test_evaluate_records_counts_correct_wrong_and_malformed_outputs():
    records = [
        {"op": "add", "question": "What is 1 + 2?", "answer": 3},
        {"op": "add", "question": "What is 2 + 2?", "answer": 4},
        {"op": "add", "question": "What is 3 + 2?", "answer": 5},
    ]
    outputs = [" Answer: 3", " Answer: 9", " not parseable"]
    vocab = sorted(set(
        "".join(record["question"] for record in records)
        + "".join(outputs)
        + "User: \nAssistant:"
        + EOS
    ))
    tokenizer = CharTokenizer(vocab=vocab)
    sequences = [tokenizer.encode(output + EOS) for output in outputs]
    model = ScriptedModel(tokenizer.vocab_size, sequences)

    results = evaluate_records(
        model, tokenizer, "cpu", records, max_new_tokens=40, batch_size=1
    )

    assert results["count"] == 3
    assert results["correct"] == 1
    assert results["well_formed"] == 2
    assert results["per_op"]["add"]["exact_match_accuracy"] == 1 / 3
    assert len(results["per_op"]["add"]["failures"]) == 2
    assert results["per_op"]["add"]["failures"][1]["predicted"] is None
    assert len(results["exact_match_ci95"]) == 2
    persisted = json.loads(json.dumps(results))
    assert len(persisted["per_op"]["add"]["exact_match_ci95"]) == 2


def test_batched_and_unbatched_evaluation_match():
    records = [
        {"op": "add", "question": "What is 1 + 2?", "answer": 3},
        {"op": "add", "question": "What is 2 + 1?", "answer": 3},
        {"op": "add", "question": "What is 2 + 2?", "answer": 4},
    ]
    output = " Answer: 3"
    prompt = "User: What is 1 + 2?\nAssistant:"
    vocab = sorted(set(prompt + output + EOS))
    tokenizer = CharTokenizer(vocab=vocab)
    sequence = tokenizer.encode(output + EOS)

    def run(batch_size):
        model = ScriptedModel(tokenizer.vocab_size, [sequence])
        return evaluate_records(
            model, tokenizer, "cpu", records,
            max_new_tokens=40, batch_size=batch_size,
        )

    unbatched = run(1)
    batched = run(3)
    assert batched == unbatched


def test_lookup_uses_canonical_questions_and_ngram_is_deterministic():
    training = [{
        "op": "add",
        "question": "What is 3 + 5?",
        "solution": "Add the numbers.",
        "answer": 8,
    }]
    queries = [
        {"op": "add", "question": "What is 5 + 3?", "answer": 8},
        {"op": "add", "question": "What is 2 + 1?", "answer": 3},
    ]
    assert lookup_predictions(training, queries) == [8, None]
    ngram = CharacterNgram(training)
    prompt = "User: What is 3 + 5?\nAssistant:"
    assert ngram.complete(prompt) == ngram.complete(prompt)


def test_digit_bands_and_algorithmic_baseline_are_reported():
    records = [
        {"op": "add", "question": "What is 12 + 34?", "answer": 46},
        {"op": "add", "question": "What is 1234 + 5678?", "answer": 6912},
    ]
    predictions = [46, None]
    summary = summarize_predictions(records, predictions)
    assert "1-3_digit_operands" in summary["per_operand_digit_band"]
    assert "4_digit_operands" in summary["per_operand_digit_band"]
    assert summary["per_operand_digit_band"]["1-3_digit_operands"]["correct"] == 1

    baselines = evaluate_baselines([], records)
    assert baselines["algorithmic"]["count"] == 2
    assert baselines["algorithmic"]["correct"] == 2


def test_final_set_requires_explicit_opt_in_and_records_data_hash(
    tmp_path, monkeypatch
):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    record = {"op": "add", "question": "What is 1 + 2?", "answer": 3}
    for split in ("eval_id", "eval_ood", "eval_final"):
        (eval_dir / f"{split}.jsonl").write_text(
            json.dumps(record) + "\n", encoding="utf-8"
        )

    monkeypatch.setattr(
        "evaluate.load_checkpoint", lambda checkpoint, device: (None, None, "cpu")
    )
    evaluated_splits = []

    def fake_evaluate_records(model, tokenizer, device, records, *_args):
        evaluated_splits.append(records[0]["question"])
        return {"count": len(records)}

    monkeypatch.setattr("evaluate.evaluate_records", fake_evaluate_records)
    result = evaluate_checkpoint("unused.pt", eval_dir=eval_dir, device="cpu")

    assert set(result["sets"]) == {"eval_id", "eval_ood"}
    assert len(evaluated_splits) == 2
    evaluated_splits.clear()
    final_result = evaluate_checkpoint(
        "unused.pt", eval_dir=eval_dir, device="cpu", include_final=True
    )
    assert set(final_result["sets"]) == {"eval_id", "eval_ood", "eval_final"}
    assert set(final_result["evaluation_data_sha256"]) == {
        "eval_id", "eval_ood", "eval_final"
    }
    assert len(evaluated_splits) == 3
