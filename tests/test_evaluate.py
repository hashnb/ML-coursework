"""Check metric direction, subgroup denominators and the frozen configuration."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data import FEATURES
from src.evaluate import fixed_models, prediction_metrics, read_frozen, subgroup_errors, synthetic_customer


class EvaluationTests(unittest.TestCase):
    def test_known_errors_and_probability_metrics(self):
        metrics = prediction_metrics([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.7, 0.4, 0.8])
        for key in ["tn", "fp", "fn", "tp"]:
            self.assertEqual(metrics[key], 1)
        for key in ["accuracy", "precision", "recall", "f1"]:
            self.assertEqual(metrics[key], 0.5)
        self.assertEqual(metrics["roc_auc"], 0.75)
        self.assertAlmostEqual(metrics["average_precision"], 5 / 6)

    def test_subgroup_denominators_and_absent_class(self):
        frame = pd.DataFrame({"gender": ["Female", "Female", "Male", "Male"],
                              "SeniorCitizen": ["0", "1", "0", "1"], "Churn": [0, 0, 1, 1]})
        groups = subgroup_errors(frame, [0, 1, 0, 1])
        female = groups.loc[(groups.feature == "gender") & (groups.group == "Female")].iloc[0]
        self.assertTrue(np.isnan(female.recall))
        self.assertEqual(female.false_positive_rate, 0.5)
        self.assertTrue(groups.groupby("feature").customers.sum().eq(4).all())
        self.assertTrue((groups[["tn", "fp", "fn", "tp"]].sum(axis=1) == groups.customers).all())

    def test_frozen_selection_and_demo_schema(self):
        frozen, baselines = read_frozen()
        models = fixed_models(frozen, baselines)
        self.assertEqual(len(models), 7)
        self.assertEqual(frozen["selected_model"], "KNN")
        self.assertEqual(models["Tuned: KNN"]["classifier"].n_neighbors, 25)
        self.assertEqual(models["Tuned: KNN"]["classifier"].weights, "uniform")
        self.assertEqual(set(synthetic_customer()), set(FEATURES))
        for pipeline in models.values():
            self.assertFalse(hasattr(pipeline["preprocessing"], "transformers_"))

    def test_changed_snapshot_and_post_test_search_are_rejected(self):
        from src.train import run_tuning
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "outputs").mkdir()
            (root / "outputs/frozen_configuration.json").write_text("{}", encoding="utf-8")
            with patch("src.evaluate.ROOT", root):
                with self.assertRaisesRegex(ValueError, "frozen configuration changed"):
                    read_frozen()
            (root / "outputs/evaluation_record.json").write_text("{}", encoding="utf-8")
            with patch("src.train.ROOT", root):
                with self.assertRaisesRegex(ValueError, "tuning is closed"):
                    run_tuning()


if __name__ == "__main__":
    unittest.main()
