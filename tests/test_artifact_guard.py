from __future__ import annotations

import importlib
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from artifact_guard import refuse_existing_outputs


class ArtifactGuardTests(unittest.TestCase):
    def load_local_script(self, module_name: str):
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name:
                self.skipTest(
                    f"{module_name} is intentionally outside the minimal Git allowlist; "
                    "this integration guard runs only in the full local workspace."
                )
            raise

    def test_refuses_existing_output_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "reviewed.csv"
            path.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                refuse_existing_outputs([path])
            self.assertEqual(path.read_text(encoding="utf-8"), "preserve")

    def test_allows_existing_output_only_with_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "reviewed.csv"
            path.write_text("old", encoding="utf-8")
            refuse_existing_outputs([path], overwrite=True)
            self.assertEqual(path.read_text(encoding="utf-8"), "old")

    def test_immutable_output_cannot_be_overwritten_even_with_flag(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frozen.md"
            path.write_text("frozen", encoding="utf-8")
            with self.assertRaises(PermissionError):
                refuse_existing_outputs([path], overwrite=True, immutable_paths=[path])
            self.assertEqual(path.read_text(encoding="utf-8"), "frozen")

    def test_explicitly_protected_output_cannot_be_overwritten_even_with_flag(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "protected.csv"
            path.write_text("frozen", encoding="utf-8")
            with self.assertRaises(PermissionError):
                refuse_existing_outputs([path], overwrite=True, protected_paths=[path])
            self.assertEqual(path.read_text(encoding="utf-8"), "frozen")

    def test_missing_outputs_do_not_block(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "new.csv"
            refuse_existing_outputs([path])
            self.assertFalse(path.exists())

    def test_stage6_refuses_existing_outputs_before_any_data_read(self):
        stage = self.load_local_script("run_stage6_baselines")
        with tempfile.TemporaryDirectory() as temp:
            existing = Path(temp) / "existing.csv"
            existing.write_text("keep", encoding="utf-8")
            with patch.object(stage, "PREDICTIONS_PATH", existing), patch.object(
                stage, "REPORT_PATH", Path(temp) / "new.md"
            ), patch(
                "argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(overwrite=False),
            ):
                with self.assertRaises(FileExistsError):
                    stage.main()
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")

    def test_stage7_refuses_existing_outputs_before_any_data_read(self):
        stage = self.load_local_script("run_stage7_tree_models")
        with tempfile.TemporaryDirectory() as temp:
            existing = Path(temp) / "existing.csv"
            existing.write_text("keep", encoding="utf-8")
            with patch.object(stage, "PREDICTIONS_PATH", existing), patch.object(
                stage, "REPORT_PATH", Path(temp) / "new.md"
            ), patch(
                "argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(overwrite=False),
            ):
                with self.assertRaises(FileExistsError):
                    stage.main()
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")

    def test_stage8_report_is_immutable_even_with_overwrite(self):
        stage = self.load_local_script("run_stage8_calibration")
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "frozen.md"
            report.write_text("keep", encoding="utf-8")
            with patch.object(stage, "PREDICTIONS_PATH", Path(temp) / "p.csv"), patch.object(
                stage, "REPORT_PATH", report
            ), patch.object(stage, "RELIABILITY_PATH", Path(temp) / "r.csv"), patch.object(
                stage, "PLOT_PATH", Path(temp) / "p.png"
            ), patch(
                "argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(overwrite=True),
            ):
                with self.assertRaises(PermissionError):
                    stage.main()
            self.assertEqual(report.read_text(encoding="utf-8"), "keep")

    def test_stage9_report_is_immutable_even_with_overwrite(self):
        stage = self.load_local_script("run_stage9_subgroup_audit")
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "frozen.md"
            report.write_text("keep", encoding="utf-8")
            with patch.object(stage, "GROUP_METRICS_PATH", Path(temp) / "g.csv"), patch.object(
                stage, "GAP_SUMMARY_PATH", Path(temp) / "gap.csv"
            ), patch.object(stage, "REPORT_PATH", report), patch.object(
                stage, "PLOT_PATH", Path(temp) / "p.png"
            ), patch(
                "argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(overwrite=True),
            ):
                with self.assertRaises(PermissionError):
                    stage.main()
            self.assertEqual(report.read_text(encoding="utf-8"), "keep")

    def test_dashboard_refuses_existing_html_before_any_input_read(self):
        from dashboard import build_dashboard as stage

        with tempfile.TemporaryDirectory() as temp:
            dashboard = Path(temp)
            existing = dashboard / "index.html"
            existing.write_text("keep", encoding="utf-8")
            with patch.object(stage, "DASHBOARD", dashboard), patch(
                "argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(overwrite=False),
            ):
                with self.assertRaises(FileExistsError):
                    stage.main()
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")


class GitAllowlistTests(unittest.TestCase):
    APPROVED = [
        "LICENSE", ".gitignore", "README.md", "requirements.txt",
        ".github/workflows/tests.yml", "dashboard/build_dashboard.py",
        "dashboard/index.html", "docs/dataset.md", "docs/reproducibility.md",
        "reports/model_card.md", "scripts/artifact_guard.py",
        "tests/test_artifact_guard.py", "tests/test_dashboard_validation.py",
        "tests/test_inspect_workbook.py", "tests/test_preprocessing.py",
        "tests/test_split_validation.py", "tests/test_stage10_metric_helpers.py",
    ]
    EXCLUDED = [
        "dashboard/index_public_safe.html",
        "data/raw/original_customer_records.xls",
        "data/evaluation/customer_level_predictions.csv",
        "data/models/frozen_model.joblib",
        "scripts/run_stage6_baselines.py",
        "scripts/run_stage7_tree_models.py",
        "scripts/run_stage8_calibration.py",
        "scripts/run_stage9_subgroup_audit.py",
        "reports/stage10_holdout_access_lock.json",
        "reports/stage10_final_evaluation_protocol.md",
        "reports/stage10_model_freeze.json",
        "scripts/run_stage10_final_evaluation.py",
        "scripts/run_stage10_authorized_recovery.py",
        "data/models/stage10_random_forest_sigmoid.joblib",
        "reports/stage11_feature_importance.md",
        "reports/stage11_permutation_importance.csv",
        "reports/stage11_impurity_importance.csv",
        "reports/stage10_final_holdout_metrics.json",
        ".venv/pyvenv.cfg",
        "tmp/diagnostic.tmp",
    ]

    def is_ignored(self, path):
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", "--", path],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertIn(result.returncode, (0, 1), msg=result.stderr)
        return result.returncode == 0

    def test_exact_17_approved_paths_are_not_ignored(self):
        for path in self.APPROVED:
            with self.subTest(path=path):
                self.assertFalse(self.is_ignored(path), f"Approved path unexpectedly ignored: {path}")

    def test_representative_unapproved_paths_are_ignored(self):
        for path in self.EXCLUDED:
            with self.subTest(path=path):
                self.assertTrue(self.is_ignored(path), f"Excluded path is not ignored: {path}")



if __name__ == "__main__":
    unittest.main()
