import torch

from data_format import render
from model import CharTokenizer
from run_experiments import (
    _answer_digit_positions,
    _gap_interval,
    teacher_forced_answer_digit_accuracy,
)


def test_memorisation_gap_interval_is_non_degenerate_at_zero_accuracy():
    train = {"correct": 0, "count": 400, "exact_match_accuracy": 0.0}
    heldout = {"correct": 0, "count": 2000, "exact_match_accuracy": 0.0}
    low, high = _gap_interval(train, heldout)
    assert low < 0 < high


def test_answer_digit_positions_include_every_answer_digit():
    plain = "User: Q\nAssistant: Answer: 12\x04"
    reversed_text = "User: Q\nAssistant: Answer (reversed): 21\x04"

    assert [plain[i] for i in _answer_digit_positions(plain, "plain")] == ["1", "2"]
    assert [
        reversed_text[i]
        for i in _answer_digit_positions(reversed_text, "reversed")
    ] == ["2", "1"]


def test_teacher_forced_digit_accuracy_includes_final_answer_digit():
    record = {
        "op": "mul_digit",
        "question": "What is 4 * 3?",
        "solution": "Multiply: 4 * 3 = 12.",
        "answer": 12,
    }
    text = render(record)
    tokenizer = CharTokenizer(text=text)
    ids = tokenizer.encode(text)
    positions = _answer_digit_positions(text, "plain")

    class ScriptedTeacherModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block_size = len(ids)

        def forward(self, input_ids):
            logits = torch.full(
                (*input_ids.shape, tokenizer.vocab_size), -10.0
            )
            for position in range(input_ids.shape[1]):
                logits[:, position, ids[position + 1]] = 10.0
            wrong_id = next(
                token_id for token_id in range(tokenizer.vocab_size)
                if token_id != ids[positions[-1]]
            )
            logits[:, positions[-1] - 1, ids[positions[-1]]] = -10.0
            logits[:, positions[-1] - 1, wrong_id] = 10.0
            return logits, None

    result = teacher_forced_answer_digit_accuracy(
        ScriptedTeacherModel(), tokenizer, "cpu", [record], "plain"
    )

    assert result == {"correct": 1, "count": 2, "accuracy": 0.5}
