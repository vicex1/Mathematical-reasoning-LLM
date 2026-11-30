import json
import re

from data_format import canonical_question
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
        output_format="both",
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


def test_generated_splits_use_independent_seeds_and_canonical_dedup(tmp_path):
    data_dir = tmp_path / "data"
    eval_dir = tmp_path / "eval"
    train_path, eval_id_path, eval_ood_path = generate_dataset(
        data_dir, train_per_op=20, eval_per_op=10, seed=121,
        eval_seed=122, ood_seed=123, eval_dir=eval_dir,
    )
    train_questions = {
        canonical_question(record["question"])
        for record in map(json.loads, train_path.read_text().splitlines())
    }
    id_records = [json.loads(line) for line in eval_id_path.read_text().splitlines()]
    ood_records = [json.loads(line) for line in eval_ood_path.read_text().splitlines()]
    id_questions = {canonical_question(record["question"]) for record in id_records}
    ood_questions = {canonical_question(record["question"]) for record in ood_records}
    assert train_questions.isdisjoint(id_questions)
    assert train_questions.isdisjoint(ood_questions)
    assert id_questions.isdisjoint(ood_questions)
    assert all(len([r for r in id_records if r["op"] == op]) == 10 for op in OPS)

    final_path = eval_dir / "eval_final.jsonl"
    assert final_path.exists()
    final_records = [
        json.loads(line) for line in final_path.read_text().splitlines()
    ]
    assert len(final_records) == 10 * len(OPS)
    final_questions = {
        canonical_question(record["question"]) for record in final_records
    }
    assert final_questions.isdisjoint(train_questions)
    assert final_questions.isdisjoint(id_questions)
    assert final_questions.isdisjoint(ood_questions)
    assert all(
        sum(record["op"] == op for record in final_records) == 10
        for op in OPS
    )


def test_default_generation_meets_phase_one_sample_sizes(tmp_path):
    train_path, id_path, ood_path = generate_dataset(
        tmp_path / "data", seed=901, eval_dir=tmp_path / "eval"
    )
    train_records = [json.loads(line) for line in train_path.read_text().splitlines()]
    id_records = [json.loads(line) for line in id_path.read_text().splitlines()]
    ood_records = [json.loads(line) for line in ood_path.read_text().splitlines()]
    assert len(train_records) == 10_000
    for records in (id_records, ood_records):
        assert len(records) == 2_000
        assert all(sum(record["op"] == op for record in records) >= 500 for op in OPS)
