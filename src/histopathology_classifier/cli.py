"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score

from .baseline import train_logistic_baseline
from .data import load_numpy_dataset, make_demo_dataset
from .neural import build_cnn, build_mlp


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact histopathology image classifiers")
    parser.add_argument("--data-dir", help="directory containing X/y train/test NumPy arrays")
    parser.add_argument("--model", choices=["logistic", "mlp", "cnn"], default="logistic")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--output-dir", default="artifacts/run")
    args = parser.parse_args()

    dataset = load_numpy_dataset(args.data_dir) if args.data_dir else make_demo_dataset()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if args.model == "logistic":
        metrics, model = train_logistic_baseline(dataset)
        payload = metrics.to_dict()
        joblib.dump(model, output / "logistic_baseline.joblib")
    else:
        builder = build_mlp if args.model == "mlp" else build_cnn
        model = builder(tuple(dataset.X_train.shape[1:]), dataset.classes)
        model.fit(
            dataset.X_train,
            dataset.y_train,
            validation_split=0.2,
            epochs=args.epochs,
            batch_size=128,
            verbose=2,
        )
        probabilities = model.predict(dataset.X_test, verbose=0)
        predictions = probabilities.argmax(axis=1)
        payload = {
            "accuracy": float(accuracy_score(dataset.y_test, predictions)),
            "macro_f1": float(f1_score(dataset.y_test, predictions, average="macro")),
            "weighted_f1": float(f1_score(dataset.y_test, predictions, average="weighted")),
        }
        model.save(output / f"{args.model}.keras")

    (output / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))

