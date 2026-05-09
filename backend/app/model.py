from __future__ import annotations

from pathlib import Path

import numpy as np
from xgboost import XGBClassifier


def build_model(**overrides) -> XGBClassifier:
    params = {
        "n_estimators": 420,
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 2,
        "gamma": 0.05,
        "reg_alpha": 0.01,
        "reg_lambda": 1.5,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": 42,
    }
    params.update(overrides)
    return XGBClassifier(
        **params,
    )


def save_model(model: XGBClassifier, path: str) -> None:
    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))


def load_model(path: str) -> XGBClassifier:
    model = build_model()
    model.load_model(path)
    return model


def predict_up_probability(model: XGBClassifier, x: np.ndarray) -> float:
    p = model.predict_proba(x)[0, 1]
    return float(p)

