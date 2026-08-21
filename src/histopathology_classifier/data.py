"""NumPy dataset loading, validation and demo generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ImageDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    @property
    def classes(self) -> int:
        return int(np.unique(np.concatenate([self.y_train, self.y_test])).size)


def _normalise(images: np.ndarray) -> np.ndarray:
    values = np.asarray(images, dtype=np.float32)
    if values.ndim != 4:
        raise ValueError(f"Expected images shaped (n, height, width, channels), got {values.shape}")
    if values.max(initial=0) > 1.0:
        values /= 255.0
    return values


def _labels(labels: np.ndarray) -> np.ndarray:
    return np.asarray(labels).reshape(-1).astype(np.int64)


def load_numpy_dataset(directory: str | Path) -> ImageDataset:
    root = Path(directory)
    names = ["X_train.npy", "y_train.npy", "X_test.npy", "y_test.npy"]
    missing = [name for name in names if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing dataset arrays: {', '.join(missing)}")
    dataset = ImageDataset(
        _normalise(np.load(root / "X_train.npy")),
        _labels(np.load(root / "y_train.npy")),
        _normalise(np.load(root / "X_test.npy")),
        _labels(np.load(root / "y_test.npy")),
    )
    if len(dataset.X_train) != len(dataset.y_train) or len(dataset.X_test) != len(dataset.y_test):
        raise ValueError("Image and label counts do not match")
    return dataset


def make_demo_dataset(
    train_per_class: int = 32,
    test_per_class: int = 10,
    classes: int = 9,
    seed: int = 21,
) -> ImageDataset:
    """Generate small colour/texture classes for a zero-download smoke test."""

    rng = np.random.default_rng(seed)

    def build(samples_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        images: list[np.ndarray] = []
        labels: list[int] = []
        for label in range(classes):
            base = np.zeros((28, 28, 3), dtype=np.float32)
            channel = label % 3
            base[..., channel] = 0.35 + 0.06 * label
            stripe = 2 + label % 5
            if label % 2:
                base[:, ::stripe, (channel + 1) % 3] = 0.9
            else:
                base[::stripe, :, (channel + 2) % 3] = 0.9
            start = 3 + (label * 2) % 14
            base[start : start + 7, start : start + 7, :] += 0.25
            for _ in range(samples_per_class):
                image = np.clip(base + rng.normal(0, 0.06, base.shape), 0, 1)
                images.append(image)
                labels.append(label)
        order = rng.permutation(len(labels))
        return np.asarray(images)[order], np.asarray(labels)[order]

    X_train, y_train = build(train_per_class)
    X_test, y_test = build(test_per_class)
    return ImageDataset(X_train, y_train, X_test, y_test)

