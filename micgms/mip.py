"""MIP, Microclimate Intercorrelation-based Prediction (mist layer, on the sensor node).

When ONE sensor of a node fails, its value is estimated from the concurrent readings of the
node's other four sensors plus Hour and Night. One model per target variable; the model is
chosen by day-grouped cross-validation on the training data, as in the paper.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from . import VARIABLES
from .data import time_features


def candidates(seed: int = 0) -> dict:
    c = {
        "LR": make_pipeline(StandardScaler(), LinearRegression()),
        "kNN": make_pipeline(MinMaxScaler(), KNeighborsRegressor(n_neighbors=10, weights="distance")),
        "DT": DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=seed),
        "SVR": make_pipeline(MinMaxScaler(), SVR(C=10.0)),
        "RF": RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "MLP": make_pipeline(MinMaxScaler(), MLPRegressor((64, 32), max_iter=500, early_stopping=True, random_state=seed)),
    }
    try:
        from lightgbm import LGBMRegressor
        c["LightGBM"] = LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1, random_state=seed)
    except ImportError:
        pass
    try:
        from xgboost import XGBRegressor
        c["XGBoost"] = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=seed)
    except ImportError:
        pass
    return c


def features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    return pd.concat([df[[v for v in VARIABLES if v != target]], time_features(df.index)], axis=1)


class MIP:
    def __init__(self):
        self.models: dict[str, object] = {}
        self.cv_scores: dict[str, dict[str, float]] = {}

    def fit(self, train: pd.DataFrame, only: list[str] | None = None, folds: int = 5) -> MIP:
        train = train.dropna()
        groups = train.index.date
        for target in VARIABLES:
            X, y = features(train, target), train[target]
            scores = {}
            for name, model in candidates().items():
                if only and name not in only:
                    continue
                cv = GroupKFold(n_splits=folds)
                scores[name] = float(np.mean(cross_val_score(model, X, y, cv=cv, groups=groups, scoring="r2")))
            best = max(scores, key=scores.get)
            self.models[target] = candidates()[best].fit(X, y)
            self.cv_scores[target] = scores
        return self

    def selected(self) -> dict[str, str]:
        return {t: max(s, key=s.get) for t, s in self.cv_scores.items()}

    def predict(self, df: pd.DataFrame, target: str) -> np.ndarray:
        return self.models[target].predict(features(df, target))

    def predict_one(self, reading: dict[str, float], target: str, ts: pd.Timestamp) -> float:
        row = pd.DataFrame([reading], index=pd.DatetimeIndex([ts]))
        return float(self.predict(row, target)[0])

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> MIP:
        return joblib.load(path)
