"""Interpretable multinomial logistic-regression baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import ImageDataset


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    macro_f1: float
    weighted_f1: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def train_logistic_baseline(
    dataset: ImageDataset, *, C: float = 0.01, random_state: int = 42
) -> tuple[Metrics, Pipeline]:
    X_train = dataset.X_train.reshape(len(dataset.X_train), -1)
    X_test = dataset.X_test.reshape(len(dataset.X_test), -1)
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=C,
                    max_iter=1500,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(X_train, dataset.y_train)
    predictions = model.predict(X_test)
    metrics = Metrics(
        accuracy=float(accuracy_score(dataset.y_test, predictions)),
        macro_f1=float(f1_score(dataset.y_test, predictions, average="macro")),
        weighted_f1=float(f1_score(dataset.y_test, predictions, average="weighted")),
    )
    return metrics, model

