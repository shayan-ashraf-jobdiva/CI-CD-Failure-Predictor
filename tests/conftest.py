import pytest

from iew.config import Config


@pytest.fixture
def small_cfg(tmp_path):
    """Small synthetic config writing into a temp directory."""
    return Config.from_dict(
        {
            "data": {
                "source": "synthetic",
                "processed_dir": str(tmp_path / "processed"),
                "stride": 1,
                "synthetic": {
                    "n_machines": 3,
                    "n_minutes": 3000,
                    "n_metrics": 6,
                    "n_incidents": 6,
                    "precursor_min": 12,
                    "precursor_strength": 4.0,
                    "seed": 1,
                },
            },
            "labels": {"horizon_min": 10},
            "features": {"windows": [5, 15, 30]},
            "split": {"train_frac": 0.6, "val_frac": 0.2},
        }
    )
