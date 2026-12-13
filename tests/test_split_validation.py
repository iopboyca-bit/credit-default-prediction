from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from audit_splits import validate_grouped_folds, validate_partition_manifest
except ModuleNotFoundError as exc:
    if exc.name != "audit_splits":
        raise
    validate_grouped_folds = validate_partition_manifest = None


@unittest.skipIf(
    validate_partition_manifest is None,
    "audit_splits.py and verify_preprocessing.py are intentionally outside the "
    "minimal Git allowlist; these integration tests run only in the full local workspace.",
)
class SplitValidationTests(unittest.TestCase):
    def test_accepts_synthetic_partition_manifest(self):
        manifest = pd.Series(
            ["train", "train", "train", "train", "holdout", "holdout"],
            index=[101, 102, 103, 104, 201, 202],
        )
        training = pd.DataFrame(index=[101, 102, 103, 104])
        validate_partition_manifest(
            manifest, training, expected_counts={"train": 4, "holdout": 2}
        )

    def test_rejects_training_ids_outside_synthetic_training_partition(self):
        manifest = pd.Series(["train", "train", "holdout"], index=[101, 102, 201])
        training = pd.DataFrame(index=[101, 201])
        with self.assertRaisesRegex(AssertionError, "do not match"):
            validate_partition_manifest(
                manifest, training, expected_counts={"train": 2, "holdout": 1}
            )

    def test_accepts_duplicate_profiles_confined_to_one_fold(self):
        groups = pd.Series([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], index=range(10))
        folds = pd.Series([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], index=range(10))
        validate_grouped_folds(groups, folds, n_splits=5)

    def test_rejects_duplicate_profile_split_across_folds(self):
        groups = pd.Series([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], index=range(10))
        folds = pd.Series([0, 1, 1, 1, 2, 2, 3, 3, 4, 4], index=range(10))
        with self.assertRaisesRegex(AssertionError, "profiles cross"):
            validate_grouped_folds(groups, folds, n_splits=5)

    def test_rejects_incomplete_fold_labels(self):
        groups = pd.Series([0, 1, 2, 3], index=range(4))
        folds = pd.Series([0, 1, 1, 2], index=range(4))
        with self.assertRaisesRegex(AssertionError, "fold label"):
            validate_grouped_folds(groups, folds, n_splits=5)

    def test_critical_validation_scripts_contain_no_optimizable_assert_statements(self):
        for relative_path in ("scripts/audit_splits.py", "scripts/verify_preprocessing.py"):
            tree = ast.parse((ROOT / relative_path).read_text(encoding="utf-8"))
            self.assertFalse(
                any(isinstance(node, ast.Assert) for node in ast.walk(tree)),
                msg=f"{relative_path} still contains an assert statement",
            )


if __name__ == "__main__":
    unittest.main()
