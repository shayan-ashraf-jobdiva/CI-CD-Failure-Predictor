import numpy as np
import pandas as pd
import pytest

from iew.models.metrics import (
    incident_report,
    pr_auc,
    recall_at_precision,
    threshold_for_precision,
)


def test_pr_auc_perfect_and_undefined():
    y = np.array([0, 0, 1, 1])
    assert pr_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert np.isnan(pr_auc(np.zeros(4), np.arange(4)))


def test_recall_at_precision():
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    assert recall_at_precision(y, s, 1.0) == pytest.approx(2 / 3)  # top-2 are pure
    assert recall_at_precision(y, s, 0.7) == pytest.approx(1.0)  # all 3 positives at precision 0.75


def test_recall_at_unreachable_precision_is_zero():
    y = np.array([0, 0, 1])
    s = np.array([0.9, 0.8, 0.1])
    assert recall_at_precision(y, s, 0.9) == 0.0


def test_threshold_for_precision_meets_target():
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    thr = threshold_for_precision(y, s, 0.7)
    alert = s >= thr
    assert (y[alert].sum() / alert.sum()) >= 0.7
    assert y[alert].sum() == 3  # picks the max-recall threshold meeting the target


def test_threshold_without_positives_alerts_on_nothing():
    s = np.array([0.1, 0.5])
    assert not (s >= threshold_for_precision(np.zeros(2), s, 0.5)).any()


def _toy_frame():
    # Horizon 3, onsets at t=5 and t=10 (rows inside incidents are absent, as in the real splits).
    t = [0, 1, 2, 3, 4, 7, 8, 9]
    return pd.DataFrame(
        {
            "machine": "a",
            "timestamp": pd.Timestamp("2020-01-01") + pd.to_timedelta(t, unit="min"),
            "y": [0, 0, 1, 1, 1, 1, 1, 1],
            "steps_to_onset": [5, 4, 3, 2, 1, 3, 2, 1],
        }
    )


def test_incident_report_hand_computed():
    df = _toy_frame()
    score = np.array([0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1])  # false alarm at t0, one warning at t3
    r = incident_report(df, score, 0.5, interval_s=60, stride=1)
    assert (r.n_incidents, r.n_warned) == (2, 1)
    assert r.incident_recall == pytest.approx(0.5)
    assert r.median_lead_s == pytest.approx(120.0)
    assert r.row_precision == pytest.approx(0.5)
    assert r.row_recall == pytest.approx(1 / 6)
    assert r.false_positive_rate == pytest.approx(0.5)  # 1 of the 2 negative rows alerts
    assert r.false_alarms_per_machine_day == pytest.approx(1 / (2 / 1440))  # 1 FP over 2 negative minutes


def test_incident_report_stride_scales_observation_time():
    df = _toy_frame()
    score = np.array([0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1])
    base = incident_report(df, score, 0.5, stride=1).false_alarms_per_machine_day
    thin = incident_report(df, score, 0.5, stride=5).false_alarms_per_machine_day
    assert thin == pytest.approx(base / 5)


def test_lead_time_uses_earliest_alert():
    df = _toy_frame()
    score = np.array([0.1, 0.1, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1])  # alerts at steps 3,2,1 of incident 1
    assert incident_report(df, score, 0.5).median_lead_s == pytest.approx(180.0)
