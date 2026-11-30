from run_supervised_curriculum import (
    _add_guard_file,
    _previous_experiment_question_files,
)


def test_previous_evaluation_guard_uses_final_and_previous_level4_only(tmp_path):
    final_holdout = tmp_path / "eval_final.jsonl"
    final_holdout.write_text('{"question":"reserved final"}\n')
    previous_run = tmp_path / "runs" / "phase3_1"
    (previous_run / "seed_11").mkdir(parents=True)
    eval_root = tmp_path / "eval" / "curriculum" / "phase3_1"
    level4 = eval_root / "seed_11" / "level_4"
    level4.mkdir(parents=True)
    (level4 / "eval_id.jsonl").write_text('{"question":"old ID"}\n')
    (level4 / "eval_ood.jsonl").write_text('{"question":"old OOD"}\n')
    previous_data_root = tmp_path / "data" / "phase3_1"
    previous_train = (
        previous_data_root / "seed_11" / "feedback" / "level_4" / "verified.jsonl"
    )
    previous_train.parent.mkdir(parents=True)
    previous_train.write_text('{"question":"old train"}\n')
    level1 = eval_root / "seed_11" / "level_1"
    level1.mkdir()
    (level1 / "eval_id.jsonl").write_text('{"question":"old small range"}\n')

    question_files = _previous_experiment_question_files(
        previous_run,
        final_holdout,
        previous_eval_root=eval_root,
        previous_data_root=previous_data_root,
    )

    assert question_files == [
        final_holdout.resolve(),
        (level4 / "eval_id.jsonl").resolve(),
        (level4 / "eval_ood.jsonl").resolve(),
        previous_train.resolve(),
    ]


def test_guard_files_are_symlinks_with_eval_prefix(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text('{"question":"Q"}\n')
    guard = tmp_path / "guard"
    guard.mkdir()

    _add_guard_file(guard, source, 3)

    link = guard / "eval_reserved_00003.jsonl"
    assert link.is_symlink()
    assert link.read_text() == source.read_text()
