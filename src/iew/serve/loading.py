"""Where the service gets its model from.

Priority: ``MODEL_PATH`` (a bundle file, e.g. baked into the Docker image) else the MLflow model
registry (``MLFLOW_TRACKING_URI`` + ``MODEL_ALIAS``, default alias ``champion``).
"""
from __future__ import annotations

import os
from pathlib import Path

from ..models.bundle import IncidentModel

DEFAULT_ALIAS = "champion"


def load_from_registry(tracking_uri: str, alias: str = DEFAULT_ALIAS, name: str | None = None) -> tuple[IncidentModel, str]:
    """Download the bundle behind a registry alias. Returns (bundle, version string)."""
    import mlflow
    from mlflow import MlflowClient

    from ..models.train import REGISTERED_NAME

    mlflow.set_tracking_uri(tracking_uri)
    mv = MlflowClient().get_model_version_by_alias(name or REGISTERED_NAME, alias)
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=mv.source))
    files = [local] if local.is_file() else sorted(local.rglob("*.joblib"))
    if not files:
        raise FileNotFoundError(f"No .joblib bundle found under {mv.source}")
    return IncidentModel.load(files[0]), f"registry:{mv.name}/v{mv.version}@{alias}"


def load_model_from_env() -> tuple[IncidentModel, str]:
    path = os.environ.get("MODEL_PATH")
    if path:
        return IncidentModel.load(path), f"file:{Path(path).name}"
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        return load_from_registry(uri, os.environ.get("MODEL_ALIAS", DEFAULT_ALIAS))
    raise RuntimeError("Set MODEL_PATH (bundle file) or MLFLOW_TRACKING_URI (+ MODEL_ALIAS) to load a model")
