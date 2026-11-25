import json
import re

from generate_data import OPS, generate_dataset


def test_txt_and_jsonl_share_train_records_and_eval_is_disjoint(tmp_path):
    data_dir = tmp_path / "data"
    eval_dir = tmp_path / "eval"
    train_path, eval_id_path, eval_ood_path = generate_dataset(
        data_dir,
        train_per_op=8,
        eval_per_op=4,
        seed=9,
        eval_dir=eval_dir,
    )

    txt_records = []
    for example in train_path.read_text(encoding="utf-8").strip().split("\n\n"):
        match = re.fullmatch(r"User: (.+)\nAssistant: .* Answer: (-?\d+)\x04", example)
        assert match, example
        txt_records.append(match.groups())

    jsonl_path = data_dir / "train_json" / "synthetic_train.jsonl"
    jsonl_records = [
        json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(txt_records) == len(jsonl_records) == 8 * len(OPS)
    assert txt_records == [
        (record["question"], str(record["answer"])) for record in jsonl_records
    ]

    train_questions = {record["question"] for record in jsonl_records}
    eval_records = [
        json.loads(line)
        for path in (eval_id_path, eval_ood_path)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    eval_questions = {record["question"] for record in eval_records}
    assert len(eval_records) == 2 * 4 * len(OPS)
    assert train_questions.isdisjoint(eval_questions)
    assert eval_id_path.parent == eval_dir
