import numpy as np

from scripts.train_subject import split_subject_trials


def test_trial_split_is_disjoint_stratified_and_reproducible():
    labels = np.tile(np.arange(4), 20)
    a = split_subject_trials(labels, seed=8)
    b = split_subject_trials(labels, seed=8)
    assert all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3]))
    assert not (set(a[0]) & set(a[1]) or set(a[0]) & set(a[2]) or set(a[1]) & set(a[2]))
    assert set(np.concatenate(a[:3])) == set(range(len(labels)))
    assert all(np.all(np.bincount(labels[x], minlength=4) > 0) for x in a[:3])


def test_session_split_holds_out_complete_session():
    labels = np.tile(np.arange(4), 12)
    sessions = np.repeat(["run1", "run2", "run3"], 16)
    train, val, test, held_out = split_subject_trials(labels, seed=5, sessions=sessions)
    assert held_out == "run3"
    assert set(sessions[test]) == {held_out}
    assert held_out not in set(sessions[train])
    assert held_out not in set(sessions[val])
    assert set(np.concatenate([train, val, test])) == set(range(len(labels)))


def test_binary_left_right_split_covers_both_classes():
    labels = np.tile([0, 1], 30)
    train, val, test, session = split_subject_trials(labels, seed=4, n_classes=2)
    assert session is None
    assert all(set(labels[part]) == {0, 1} for part in (train, val, test))
