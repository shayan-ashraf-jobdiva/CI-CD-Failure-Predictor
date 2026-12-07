import numpy as np

from iew.data.labels import incident_runs, make_horizon_labels

LABEL = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0])


def test_incident_runs():
    assert incident_runs(LABEL) == [(4, 6), (10, 11)]


def test_incident_runs_min_len_drops_blips():
    assert incident_runs(LABEL, min_len=2) == [(4, 6)]


def test_incident_at_edges():
    assert incident_runs(np.array([1, 1, 0, 1])) == [(0, 2), (3, 4)]


def test_horizon_labels():
    out = make_horizon_labels(LABEL, horizon=3)
    assert out["y"].tolist() == [0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0]
    assert out["in_incident"].tolist() == [False] * 4 + [True] * 2 + [False] * 4 + [True, False]


def test_steps_to_onset():
    out = make_horizon_labels(LABEL, horizon=3)
    assert out["steps_to_onset"].iloc[0] == 4
    assert out["steps_to_onset"].iloc[3] == 1
    assert np.isnan(out["steps_to_onset"].iloc[11])


def test_onset_itself_is_not_positive_for_its_own_row():
    # The onset row is inside the incident; y must describe a *future* onset.
    out = make_horizon_labels(np.array([0, 0, 1, 1, 0, 0]), horizon=5)
    assert out["y"].tolist() == [1, 1, 0, 0, 0, 0]


def test_no_incidents():
    out = make_horizon_labels(np.zeros(10, dtype=int), horizon=3)
    assert out["y"].sum() == 0
    assert not out["in_incident"].any()
