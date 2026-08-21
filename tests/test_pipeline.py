import numpy as np

from histopathology_classifier.baseline import train_logistic_baseline
from histopathology_classifier.data import make_demo_dataset


def test_demo_dataset_shape_and_range() -> None:
    dataset = make_demo_dataset(train_per_class=5, test_per_class=2)
    assert dataset.X_train.shape == (45, 28, 28, 3)
    assert dataset.classes == 9
    assert 0 <= dataset.X_train.min() <= dataset.X_train.max() <= 1


def test_logistic_smoke_training() -> None:
    dataset = make_demo_dataset(train_per_class=8, test_per_class=3)
    metrics, model = train_logistic_baseline(dataset, C=0.1)
    assert metrics.accuracy > 0.8
    assert np.isfinite(metrics.macro_f1)
    assert hasattr(model, "predict")

