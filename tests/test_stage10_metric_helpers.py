from __future__ import annotations

import unittest

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix


def synthetic_metric_pack(y_true, probabilities, threshold):
    """Independent metric sanity check; does not import or execute Stage 10 code."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "average_precision": average_precision_score(y_true, probabilities),
        "n": len(y_true),
    }


class SyntheticMetricFormulaTests(unittest.TestCase):
    def test_confusion_counts_and_metrics_on_synthetic_data(self):
        result = synthetic_metric_pack(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.8, 0.9, 0.2]),
            0.5,
        )
        self.assertEqual(
            (result["TN"], result["FP"], result["FN"], result["TP"]),
            (1, 1, 1, 1),
        )
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.5)
        self.assertAlmostEqual(result["specificity"], 0.5)

    def test_synthetic_metric_calculation_needs_no_project_evaluation_artifacts(self):
        result = synthetic_metric_pack(
            np.array([0, 1, 0, 1]),
            np.array([0.2, 0.7, 0.4, 0.8]),
            0.5,
        )
        self.assertEqual(result["n"], 4)
        self.assertTrue(np.isfinite(result["average_precision"]))
        self.assertAlmostEqual(result["average_precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
