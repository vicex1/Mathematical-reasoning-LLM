from run_experiments import _gap_interval


def test_memorisation_gap_interval_is_non_degenerate_at_zero_accuracy():
    train = {"correct": 0, "count": 400, "exact_match_accuracy": 0.0}
    heldout = {"correct": 0, "count": 2000, "exact_match_accuracy": 0.0}
    low, high = _gap_interval(train, heldout)
    assert low < 0 < high
