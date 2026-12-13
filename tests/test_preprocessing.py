from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from preprocessing import AMOUNTS, DEMOGRAPHICS, STATUSES, build_preprocessor
except ModuleNotFoundError as exc:
    if exc.name != "preprocessing":
        raise
    AMOUNTS = DEMOGRAPHICS = STATUSES = build_preprocessor = None


@unittest.skipIf(
    build_preprocessor is None,
    "preprocessing.py is intentionally outside the minimal Git allowlist; "
    "these synthetic integration tests run only in the full local workspace.",
)
class PreprocessingTests(unittest.TestCase):
    def test_only_financial_predictors_enter_preprocessor(self):
        self.assertEqual(len(AMOUNTS + STATUSES), 19)
        self.assertTrue(set(AMOUNTS + STATUSES).isdisjoint(DEMOGRAPHICS))

    def test_synthetic_rows_produce_85_finite_columns(self):
        rows = 6
        frame = pd.DataFrame({
            column: np.arange(1, rows + 1, dtype=float) * 100
            for column in AMOUNTS
        })
        for column in STATUSES:
            frame[column] = [-2, -1, 0, 1, 2, 3]
        frame.loc[0, AMOUNTS[0]] = np.nan

        transformer = build_preprocessor()
        transformed = transformer.fit_transform(frame)
        self.assertEqual(transformed.shape, (rows, 85))
        self.assertTrue(np.isfinite(np.asarray(transformed)).all())


if __name__ == "__main__":
    unittest.main()
