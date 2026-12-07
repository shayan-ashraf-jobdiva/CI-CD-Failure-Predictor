import numpy as np
import pandas as pd
import pytest

from iew.data.synthetic import make_synthetic
from iew.data.validate import DataValidationError, validate_raw


@pytest.fixture
def raw():
    return make_synthetic(n_machines=1, n_minutes=1500, n_metrics=4, n_incidents=3, seed=5)


def test_clean_data_passes(raw):
    rep = validate_raw(raw)
    assert rep.ok, rep.errors


def test_missing_columns_fail(raw):
    rep = validate_raw(raw.drop(columns=["label"]))
    assert not rep.ok and "missing columns" in rep.errors[0]


def test_nan_column_fails(raw):
    raw["m00"] = np.nan
    assert not validate_raw(raw).ok


def test_few_nans_only_warn(raw):
    raw.loc[10, "m01"] = np.nan
    rep = validate_raw(raw)
    assert rep.ok and any("NaN" in w for w in rep.warnings)


def test_inf_fails(raw):
    raw.loc[5, "m02"] = np.inf
    assert not validate_raw(raw).ok


def test_non_monotonic_timestamps_fail(raw):
    raw.loc[[10, 11], "timestamp"] = raw.loc[[11, 10], "timestamp"].to_numpy()
    assert not validate_raw(raw).ok


def test_irregular_cadence_fails(raw):
    raw["timestamp"] = raw["timestamp"] + pd.to_timedelta(np.arange(len(raw)) * 5, unit="s")
    assert not validate_raw(raw).ok


def test_bad_labels_fail(raw):
    raw.loc[3, "label"] = 2
    assert not validate_raw(raw).ok


def test_segment_order_enforced(raw):
    raw.loc[0, "segment"] = "labelled"
    assert not validate_raw(raw).ok


def test_too_few_rows_fail(raw):
    assert not validate_raw(raw.iloc[:100]).ok


def test_raise_if_failed(raw):
    rep = validate_raw(raw.drop(columns=["segment"]))
    with pytest.raises(DataValidationError):
        rep.raise_if_failed()
