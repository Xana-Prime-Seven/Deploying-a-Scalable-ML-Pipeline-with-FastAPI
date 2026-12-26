"""Model and preprocessing tests discoverable by both pytest and unittest."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data import apply_label, process_data
from ml.model import (
    compute_model_metrics, inference, load_model,
    performance_on_categorical_slice, save_model, train_model,
)


class TestMachineLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = pd.DataFrame({
            "age": list(range(20, 80)),
            "workclass": ["Private"] * 30 + ["State-gov"] * 30,
            "salary": ["<=50K"] * 30 + [">50K"] * 30,
        })
        cls.X, cls.y, cls.encoder, cls.lb = process_data(
            cls.frame, ["workclass"], label="salary", training=True,
        )
        cls.model = train_model(cls.X, cls.y)

    def test_training_and_inference(self):
        """Training produces a fitted model with binary predictions."""
        preds = inference(self.model, self.X)
        self.assertEqual(preds.shape, self.y.shape)
        self.assertTrue(set(preds).issubset({0, 1}))
        self.assertGreater((preds == self.y).mean(), 0.8)

    def test_classification_metrics(self):
        """Precision, recall and F1 match hand-calculated values."""
        p, r, f1 = compute_model_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 0.5)
        self.assertAlmostEqual(f1, 0.5)
        self.assertEqual(compute_model_metrics([0, 0], [0, 0]), (0, 0, 0))

    def test_encoder_reused_for_unseen_categories(self):
        """Unknown values keep the trained feature count without refitting."""
        sample = pd.DataFrame({"age": [30], "workclass": ["New-category"]})
        X, y, encoder, _ = process_data(
            sample, ["workclass"], training=False, encoder=self.encoder,
        )
        self.assertIs(encoder, self.encoder)
        self.assertEqual(X.shape, (1, self.X.shape[1]))
        np.testing.assert_array_equal(X[0, 1:], [0, 0])
        self.assertEqual(y.size, 0)

    def test_save_and_load_preserve_predictions(self):
        """The fitted estimator and transformations survive serialization."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name, item in [
                ("model", self.model), ("encoder", self.encoder),
                ("lb", self.lb),
            ]:
                save_model(item, path / f"{name}.pkl")
            trained = load_model(path / "model.pkl")
            encoder = load_model(path / "encoder.pkl")
            lb = load_model(path / "lb.pkl")
            X, y, _, _ = process_data(
                self.frame, ["workclass"], label="salary", training=False,
                encoder=encoder, lb=lb,
            )
            np.testing.assert_array_equal(y, self.y)
            np.testing.assert_array_equal(
                inference(trained, X), inference(self.model, self.X),
            )

    def test_slice_metrics_match_manual_subset(self):
        """Slice performance is calculated only for the selected records."""
        value = "State-gov"
        subset = self.frame.loc[self.frame["workclass"] == value]
        X, y, _, _ = process_data(
            subset, ["workclass"], label="salary", training=False,
            encoder=self.encoder, lb=self.lb,
        )
        expected = compute_model_metrics(y, inference(self.model, X))
        result = performance_on_categorical_slice(
            self.frame, "workclass", value, ["workclass"],
            "salary", self.encoder, self.lb, self.model,
        )
        np.testing.assert_allclose(result, expected)

    def test_label_mapping(self):
        """Both classification labels are translated correctly."""
        self.assertEqual(apply_label([1]), ">50K")
        self.assertEqual(apply_label([0]), "<=50K")


if __name__ == "__main__":
    unittest.main()
