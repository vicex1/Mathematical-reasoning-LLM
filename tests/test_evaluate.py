from model import CharTokenizer, EOS
from evaluate import evaluate_records

import torch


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
            self.sequence_index += 1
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

    results = evaluate_records(model, tokenizer, "cpu", records, max_new_tokens=40)

    assert results["count"] == 3
    assert results["correct"] == 1
    assert results["well_formed"] == 2
    assert results["per_op"]["add"]["exact_match_accuracy"] == 1 / 3
    assert len(results["per_op"]["add"]["failures"]) == 2
    assert results["per_op"]["add"]["failures"][1]["predicted"] is None
