from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier


def _xgb_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
    )


def _rf_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )


def _svm_model() -> SVC:
    return SVC(C=2.0, gamma="scale", probability=True, random_state=42)


@dataclass
class StackingBundle:
    base_models: list
    meta_model: LogisticRegression


def train_stacking_classifier(
    x: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
) -> StackingBundle:
    """
    Train stacked generalization:
    base: XGBoost + RandomForest + SVM
    meta: LogisticRegression on out-of-fold base predictions
    """
    base_templates = [_xgb_model(), _rf_model(), _svm_model()]
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_meta = np.zeros((len(x), len(base_templates)), dtype=float)

    for fold_train, fold_valid in kf.split(x, y):
        x_tr, x_val = x[fold_train], x[fold_valid]
        y_tr = y[fold_train]

        for j, template in enumerate(base_templates):
            m = clone(template)
            m.fit(x_tr, y_tr)
            oof_meta[fold_valid, j] = m.predict_proba(x_val)[:, 1]

    meta = LogisticRegression(max_iter=1200, solver="lbfgs")
    meta.fit(oof_meta, y)

    fitted_base = [clone(m).fit(x, y) for m in base_templates]
    return StackingBundle(base_models=fitted_base, meta_model=meta)


def predict_stacking_probability(bundle: StackingBundle, x: np.ndarray) -> np.ndarray:
    base_preds = [m.predict_proba(x)[:, 1] for m in bundle.base_models]
    meta_x = np.column_stack(base_preds)
    return bundle.meta_model.predict_proba(meta_x)[:, 1]


def train_bagged_xgboost(
    x: np.ndarray,
    y: np.ndarray,
    n_models: int = 10,
    sample_ratio: float = 1.0,
) -> list[XGBClassifier]:
    """Bootstrap aggregating for XGBoost with soft-voting support."""
    n = len(x)
    bagged: list[XGBClassifier] = []

    for i in range(n_models):
        rs = np.random.RandomState(42 + i)
        m = max(32, int(n * sample_ratio))
        idx = rs.choice(n, size=m, replace=True)
        model = _xgb_model()
        model.fit(x[idx], y[idx])
        bagged.append(model)

    return bagged


def predict_bagged_probability(models: list[XGBClassifier], x: np.ndarray) -> np.ndarray:
    probs = np.column_stack([m.predict_proba(x)[:, 1] for m in models])
    return probs.mean(axis=1)

