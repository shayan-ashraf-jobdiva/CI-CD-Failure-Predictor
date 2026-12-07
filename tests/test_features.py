import numpy as np
import pandas as pd

from iew.data.features import build_features, feature_names
from iew.data.synthetic import make_synthetic


def _machine():
    df = make_synthetic(n_machines=1, n_minutes=1500, n_metrics=4, n_incidents=3, seed=3)
    return df.reset_index(drop=True)


def test_feature_names_match_columns():
    df = _machine()
    feats = build_features(df, (5, 15))
    assert list(feats.columns) == feature_names(["m00", "m01", "m02", "m03"], (5, 15))


def test_features_are_causal():
    """Changing future values must not change features at earlier rows."""
    df = _machine()
    base = build_features(df, (5, 15, 60))

    cut = 900
    perturbed = df.copy()
    perturbed.loc[cut:, ["m00", "m01", "m02", "m03"]] += 1000.0
    changed = build_features(perturbed, (5, 15, 60))

    pd.testing.assert_frame_equal(base.iloc[:cut], changed.iloc[:cut])
    assert not base.iloc[cut:].equals(changed.iloc[cut:])


def test_values_match_manual_computation():
    df = _machine()
    feats = build_features(df, (5,))
    t = 100
    window = df["m00"].to_numpy(dtype=np.float64)[t - 4 : t + 1]
    assert np.isclose(feats["m00__mean_5"].iloc[t], window.mean(), rtol=1e-4)
    assert np.isclose(feats["m00__std_5"].iloc[t], window.std(ddof=1), rtol=1e-3)
    assert np.isclose(feats["m00__delta_5"].iloc[t], df["m00"].iloc[t] - df["m00"].iloc[t - 5], rtol=1e-3, atol=1e-4)
    assert np.isclose(feats["m00__dev_5"].iloc[t], df["m00"].iloc[t] - window.mean(), rtol=1e-3, atol=1e-4)


def test_only_warmup_rows_are_nan():
    df = _machine()
    feats = build_features(df, (5, 15, 60))
    nan_rows = feats.isna().any(axis=1).to_numpy()
    assert nan_rows[:60].all()
    assert not nan_rows[60:].any()
