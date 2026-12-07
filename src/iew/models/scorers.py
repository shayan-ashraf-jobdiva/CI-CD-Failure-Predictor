"""Candidate models behind one interface.

Every scorer takes the *normalised* feature matrix and returns a risk score where higher means
"incident more likely within the horizon". Thresholds are chosen separately (on validation).

    zscore_baseline  static alarm rule: max |z| over raw metrics (what a threshold alert does)
    isolation_forest unsupervised, fitted on the incident-free reference split only
    logistic         linear, class-weighted
    lightgbm         gradient boosting with early stopping on validation PR-AUC
"""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

RAW_METRIC = re.compile(r"^(?!.*__)[A-Za-z]\w*$")  # raw metrics only; engineered features contain "__"


class Scorer(Protocol):
    name: str

    def fit(self, x_train, y_train, x_val, y_val, x_ref) -> "Scorer": ...
    def score(self, x) -> np.ndarray: ...


class ZScoreBaseline:
    """Alert when any raw metric strays far from its normal level: the classic static-threshold rule."""

    name = "zscore_baseline"

    def __init__(self, feature_columns: list[str]):
        self.cols = [i for i, c in enumerate(feature_columns) if RAW_METRIC.match(c)]
        if not self.cols:
            raise ValueError("No raw metric columns found for the z-score baseline")

    def fit(self, x_train, y_train, x_val, y_val, x_ref):
        return self

    def score(self, x):
        return np.abs(x[:, self.cols]).max(axis=1)


class IsolationForestScorer:
    name = "isolation_forest"

    def __init__(self, n_estimators: int = 200, max_samples: int = 512, seed: int = 0):
        self.model = IsolationForest(
            n_estimators=n_estimators, max_samples=max_samples, random_state=seed, n_jobs=-1
        )

    def fit(self, x_train, y_train, x_val, y_val, x_ref):
        self.model.fit(x_ref)
        return self

    def score(self, x):
        return -self.model.score_samples(x)


class LogisticScorer:
    name = "logistic"

    def __init__(self, C: float = 0.01, seed: int = 0):
        self.model = LogisticRegression(
            C=C, class_weight="balanced", max_iter=300, solver="lbfgs", random_state=seed
        )

    def fit(self, x_train, y_train, x_val, y_val, x_ref):
        self.model.fit(x_train, y_train)
        return self

    def score(self, x):
        return self.model.decision_function(x)


class LightGBMScorer:
    name = "lightgbm"

    def __init__(self, seed: int = 0, params: dict | None = None):
        self.params = {
            "n_estimators": 600,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.3,
            "reg_lambda": 5.0,
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        if params:
            self.params.update(params)
        self.model = None
        self.best_iteration_: int | None = None

    def fit(self, x_train, y_train, x_val, y_val, x_ref):
        import lightgbm as lgb

        pos = max(int(np.sum(y_train)), 1)
        neg = len(y_train) - pos
        self.model = lgb.LGBMClassifier(scale_pos_weight=neg / pos, **self.params)
        callbacks = []
        eval_kwargs = {}
        if len(x_val) and np.sum(y_val) > 0:
            eval_kwargs = {"eval_set": [(x_val, y_val)], "eval_metric": "average_precision"}
            callbacks = [lgb.early_stopping(60, verbose=False)]
        self.model.fit(x_train, y_train, callbacks=callbacks, **eval_kwargs)
        self.best_iteration_ = int(self.model.best_iteration_ or self.params["n_estimators"])
        return self

    def score(self, x):
        return self.model.predict_proba(x, num_iteration=self.best_iteration_)[:, 1]

    def feature_importance(self, feature_columns: list[str], top: int = 20) -> list[tuple[str, float]]:
        imp = self.model.booster_.feature_importance(importance_type="gain")
        order = np.argsort(imp)[::-1][:top]
        return [(feature_columns[i], float(imp[i])) for i in order]


def build_scorers(feature_columns: list[str], seed: int = 0) -> list[Scorer]:
    return [
        ZScoreBaseline(feature_columns),
        IsolationForestScorer(seed=seed),
        LogisticScorer(seed=seed),
        LightGBMScorer(seed=seed),
    ]


def val_pr_auc(scorer: Scorer, x_val, y_val) -> float:
    return float(average_precision_score(y_val, scorer.score(x_val))) if np.sum(y_val) else float("nan")
