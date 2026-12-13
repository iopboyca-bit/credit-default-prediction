from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dashboard.build_dashboard as dashboard_builder

SAFE_GROUP_COLUMNS = dashboard_builder.SAFE_GROUP_COLUMNS
SOURCE_EXTRA_COLUMNS = dashboard_builder.SOURCE_EXTRA_COLUMNS


def valid_row():
    return {
        "attribute": "SEX_CODE", "group": "1", "n": "300",
        "defaults": "60", "default_rate": "0.2", "precision": "0.5",
        "recall": "0.7", "specificity": "0.8", "fpr": "0.2",
        "f1": "0.58", "support": "adequate descriptive support",
    }


def valid_source_row():
    return {
        **valid_row(),
        "nondefaults": "240", "mean_predicted_risk": "0.22",
        "selection_rate": "0.3", "threshold": "0.2719",
        "accuracy": "0.8", "balanced_accuracy": "0.7",
        "average_precision": "0.55", "roc_auc": "0.77",
        "brier": "0.13", "log_loss": "0.43", "ece_10bin": "0.01",
        "TN": "200", "FP": "40", "FN": "30", "TP": "30",
        "adequately_supported": "True",
    }


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class DashboardAggregateValidationTests(unittest.TestCase):
    def test_accepts_valid_aggregate_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "summary.csv"
            write_csv(path, SAFE_GROUP_COLUMNS, [valid_row()])
            result = dashboard_builder.read_aggregate_subgroup_summary(path)
            self.assertEqual(len(result), 1)
            self.assertIs(type(result[0]["n"]), int)
            self.assertIs(type(result[0]["defaults"]), int)

    def test_rejects_identifier_columns_after_normalization(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unsafe.csv"
            fields = ["Customer ID"] + SAFE_GROUP_COLUMNS
            row = {"Customer ID": "synthetic-001", **valid_row()}
            write_csv(path, fields, [row])
            with self.assertRaisesRegex(ValueError, "identifiers"):
                dashboard_builder.read_aggregate_subgroup_summary(path, allow_extra_columns=True)

    def test_rejects_extra_columns_in_existing_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unexpected.csv"
            fields = SAFE_GROUP_COLUMNS + ["notes"]
            write_csv(path, fields, [{**valid_row(), "notes": "unexpected"}])
            with self.assertRaisesRegex(ValueError, "exact safe column allowlist"):
                dashboard_builder.read_aggregate_subgroup_summary(path)

    def test_rejects_unknown_columns_in_fallback_source(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.csv"
            fields = SAFE_GROUP_COLUMNS + SOURCE_EXTRA_COLUMNS + ["email"]
            row = {**valid_source_row(), "email": "synthetic@example.invalid"}
            write_csv(path, fields, [row])
            with self.assertRaisesRegex(ValueError, "unexpected columns"):
                dashboard_builder.read_aggregate_subgroup_summary(path, allow_extra_columns=True)

    def test_rejects_invalid_aggregate_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad-counts.csv"
            row = valid_row()
            row["defaults"] = "301"
            write_csv(path, SAFE_GROUP_COLUMNS, [row])
            with self.assertRaisesRegex(ValueError, "aggregate counts"):
                dashboard_builder.read_aggregate_subgroup_summary(path)

    def test_rejects_nonfinite_metric_values(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad-rate.csv"
            row = valid_row()
            row["recall"] = "nan"
            write_csv(path, SAFE_GROUP_COLUMNS, [row])
            with self.assertRaisesRegex(ValueError, "Invalid recall"):
                dashboard_builder.read_aggregate_subgroup_summary(path)

    def test_both_inputs_reject_free_text_in_group_and_support(self):
        for fallback in (False, True):
            for column in ("group", "support"):
                with self.subTest(fallback=fallback, column=column), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    summary, source = root / "summary.csv", root / "source.csv"
                    row = {**valid_row(), column: "synthetic-customer-123"}
                    write_csv(source if fallback else summary, SAFE_GROUP_COLUMNS, [row])
                    with patch.object(dashboard_builder, "GROUP_SUMMARY_PATH", summary), patch.object(
                        dashboard_builder, "GROUP_SOURCE_PATH", source
                    ), self.assertRaises(ValueError):
                        dashboard_builder.ensure_aggregate_subgroup_summary()
                    if fallback:
                        self.assertFalse(summary.exists())

    def test_support_thresholds_on_both_input_paths(self):
        cases = [
            (200, 20, "adequate", True), (200, 180, "adequate descriptive support", True),
            (199, 20, "LOW_SUPPORT", True), (200, 19, "LOW_SUPPORT", True),
            (200, 181, "LOW_SUPPORT", True), (1, 1, "adequate", False),
            (199, 20, "adequate", False), (200, 19, "adequate", False),
            (200, 181, "adequate descriptive support", False), (200, 20, "LOW_SUPPORT", False),
        ]
        for fallback in (False, True):
            for n, defaults, support, accepted in cases:
                with self.subTest(fallback=fallback, n=n, defaults=defaults, support=support):
                    with tempfile.TemporaryDirectory() as temp:
                        root = Path(temp)
                        summary, source = root / "summary.csv", root / "source.csv"
                        row = dict(valid_row(), n=str(n), defaults=str(defaults),
                                   default_rate=str(defaults / n), support=support)
                        write_csv(source if fallback else summary, SAFE_GROUP_COLUMNS, [row])
                        with patch.object(dashboard_builder, "GROUP_SUMMARY_PATH", summary), patch.object(
                            dashboard_builder, "GROUP_SOURCE_PATH", source
                        ):
                            if accepted:
                                normalized = dashboard_builder.ensure_aggregate_subgroup_summary()
                                self.assertEqual(len(normalized), 1)
                                self.assertIs(type(normalized[0]["n"]), int)
                                self.assertIs(type(normalized[0]["defaults"]), int)
                                self.assertEqual(normalized[0]["n"], n)
                                self.assertEqual(normalized[0]["defaults"], defaults)
                            else:
                                with self.assertRaisesRegex(ValueError, "Support flag disagrees"):
                                    dashboard_builder.ensure_aggregate_subgroup_summary()
                                if fallback:
                                    self.assertFalse(summary.exists())

    def test_rejects_duplicate_group_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "duplicates.csv"
            write_csv(path, SAFE_GROUP_COLUMNS, [valid_row(), valid_row()])
            with self.assertRaisesRegex(ValueError, "Duplicate aggregate subgroup key"):
                dashboard_builder.read_aggregate_subgroup_summary(path)

    def test_existing_summary_is_validated_before_any_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            summary, source = root / "summary.csv", root / "source.csv"
            write_csv(summary, SAFE_GROUP_COLUMNS, [{**valid_row(), "recall": "nan"}])
            write_csv(source, SAFE_GROUP_COLUMNS + SOURCE_EXTRA_COLUMNS, [valid_source_row()])
            original = summary.read_text(encoding="utf-8")
            with patch.object(dashboard_builder, "GROUP_SUMMARY_PATH", summary), patch.object(
                dashboard_builder, "GROUP_SOURCE_PATH", source
            ):
                with self.assertRaisesRegex(ValueError, "Invalid recall"):
                    dashboard_builder.ensure_aggregate_subgroup_summary()
            self.assertEqual(summary.read_text(encoding="utf-8"), original)

    def test_fallback_source_is_reduced_to_exact_safe_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            summary, source = root / "summary.csv", root / "source.csv"
            write_csv(source, SAFE_GROUP_COLUMNS + SOURCE_EXTRA_COLUMNS, [valid_source_row()])
            with patch.object(dashboard_builder, "GROUP_SUMMARY_PATH", summary), patch.object(
                dashboard_builder, "GROUP_SOURCE_PATH", source
            ):
                rows = dashboard_builder.ensure_aggregate_subgroup_summary()
            self.assertEqual(list(rows[0]), SAFE_GROUP_COLUMNS)
            self.assertIs(type(rows[0]["n"]), int)
            with summary.open("r", newline="", encoding="utf-8") as handle:
                self.assertEqual(next(csv.reader(handle)), SAFE_GROUP_COLUMNS)

    def test_fallback_rejects_identifier_and_does_not_create_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            summary, source = root / "summary.csv", root / "source.csv"
            fields = ["account_id"] + SAFE_GROUP_COLUMNS + SOURCE_EXTRA_COLUMNS
            row = {"account_id": "synthetic-001", **valid_source_row()}
            write_csv(source, fields, [row])
            with patch.object(dashboard_builder, "GROUP_SUMMARY_PATH", summary), patch.object(
                dashboard_builder, "GROUP_SOURCE_PATH", source
            ):
                with self.assertRaisesRegex(ValueError, "identifiers"):
                    dashboard_builder.ensure_aggregate_subgroup_summary()
            self.assertFalse(summary.exists())

    def test_normalizes_integral_decimal_counts_to_integers(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "decimal-counts.csv"
            row = {**valid_row(), "n": "300.0", "defaults": "60.0"}
            write_csv(path, SAFE_GROUP_COLUMNS, [row])
            validated = dashboard_builder.read_aggregate_subgroup_summary(path)
            self.assertEqual(validated[0]["n"], 300)
            self.assertEqual(validated[0]["defaults"], 60)
            self.assertIs(type(validated[0]["n"]), int)
            self.assertIs(type(validated[0]["defaults"]), int)
            self.assertEqual(dashboard_builder.supported_group_rows(validated), validated)


class DashboardPublicSuppressionTests(unittest.TestCase):
    def row(self, *, attribute="SEX_CODE", group="1", n=200, defaults=20, token="SUPPORTED"):
        return {
            "attribute": attribute, "group": group, "n": n, "defaults": defaults,
            "default_rate": str(defaults / n), "precision": "0.511", "recall": "0.622",
            "specificity": "0.733", "fpr": "0.267", "f1": "0.566",
            "support": "adequate", "_test_token": token,
        }

    def test_exact_support_thresholds_are_included(self):
        rows = [
            self.row(n=200, defaults=20, token="AT_MINIMUM"),
            self.row(n=200, defaults=180, token="AT_MAX_DEFAULTS"),
        ]
        self.assertEqual(dashboard_builder.supported_group_rows(rows), rows)

    def test_each_threshold_immediately_below_is_excluded(self):
        rows = [
            self.row(n=199, defaults=20, token="BELOW_N"),
            self.row(n=200, defaults=19, token="BELOW_DEFAULTS"),
            self.row(n=200, defaults=181, token="BELOW_NONDEFAULTS"),
        ]
        self.assertEqual(dashboard_builder.supported_group_rows(rows), [])

    def test_insufficient_defaults_and_nondefaults_are_excluded(self):
        rows = [
            self.row(n=250, defaults=19, token="FEW_DEFAULTS"),
            self.row(n=250, defaults=231, token="FEW_NONDEFAULTS"),
        ]
        self.assertEqual(dashboard_builder.supported_group_rows(rows), [])

    def test_mixed_rows_render_supported_only_and_filters_are_pruned(self):
        supported = self.row(attribute="SEX_CODE", group="1", n=300, defaults=60, token="SUPPORTED_METRIC_0_511")
        unsupported_n = self.row(attribute="AGE_BAND", group="60+", n=199, defaults=40, token="PRIVATE_SMALL_N")
        unsupported_defaults = self.row(attribute="EDUCATION_GROUP", group="4", n=300, defaults=19, token="PRIVATE_SMALL_DEFAULTS")
        unsupported_nondefaults = self.row(attribute="MARRIAGE_GROUP", group="3", n=300, defaults=281, token="PRIVATE_SMALL_NONDEFAULTS")
        validated = [supported, unsupported_n, unsupported_defaults, unsupported_nondefaults]
        visible = dashboard_builder.supported_group_rows(validated)
        options, table_html = dashboard_builder.render_subgroup_table(visible)
        rendered = options + table_html

        self.assertIn("SEX_CODE", options)
        self.assertNotIn("AGE_BAND", options)
        self.assertNotIn("EDUCATION_GROUP", options)
        self.assertNotIn("MARRIAGE_GROUP", options)
        self.assertIn("SEX_CODE", table_html)
        self.assertIn("300", table_html)
        self.assertIn("60", table_html)
        for forbidden in ("60+", "PRIVATE_SMALL_N", "PRIVATE_SMALL_DEFAULTS",
                          "PRIVATE_SMALL_NONDEFAULTS", "199", "19", "281",
                          "LOW_SUPPORT", "AGE_BAND", "EDUCATION_GROUP", "MARRIAGE_GROUP"):
            self.assertNotIn(forbidden, rendered)

    def test_filter_options_contain_only_attributes_with_supported_rows(self):
        rows = [
            self.row(attribute="SEX_CODE", group="1"),
            self.row(attribute="AGE_BAND", group="60+", n=199, defaults=20),
        ]
        options, table_html = dashboard_builder.render_subgroup_table(
            dashboard_builder.supported_group_rows(rows)
        )
        self.assertEqual(options.count("<option"), 2)
        self.assertIn("SEX_CODE", options)
        self.assertNotIn("AGE_BAND", options)
        self.assertNotIn("AGE_BAND", table_html)


class DashboardMainIntegrationTests(unittest.TestCase):
    def test_main_generates_html_with_only_supported_groups(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reports = root / "reports"
            dashboard = root / "dashboard"
            reports.mkdir()
            dashboard.mkdir()

            supported = {
                "attribute": "SEX_CODE", "group": "1", "n": "300", "defaults": "60",
                "default_rate": "0.2", "precision": "0.511", "recall": "0.622",
                "specificity": "0.733", "fpr": "0.267", "f1": "0.566",
                "support": "adequate",
            }
            unsupported_rows = [
                {**supported, "attribute": "AGE_BAND", "group": "60+", "n": "197",
                 "defaults": "40", "default_rate": str(40 / 197), "precision": "0.111",
                 "recall": "0.112", "specificity": "0.113", "fpr": "0.114",
                 "f1": "0.115", "support": "LOW_SUPPORT"},
                {**supported, "attribute": "EDUCATION_GROUP", "group": "4", "n": "300",
                 "defaults": "17", "default_rate": str(17 / 300), "precision": "0.211",
                 "recall": "0.212", "specificity": "0.213", "fpr": "0.214",
                 "f1": "0.215", "support": "LOW_SUPPORT"},
                {**supported, "attribute": "MARRIAGE_GROUP", "group": "3", "n": "300",
                 "defaults": "283", "default_rate": str(283 / 300), "precision": "0.311",
                 "recall": "0.312", "specificity": "0.313", "fpr": "0.314",
                 "f1": "0.315", "support": "LOW_SUPPORT"},
            ]
            summary = reports / "stage10_holdout_subgroup_summary.csv"
            write_csv(summary, SAFE_GROUP_COLUMNS, [supported, *unsupported_rows])

            primary = {
                "average_precision": 0.5516, "roc_auc": 0.7735, "precision": 0.5123,
                "recall": 0.5825, "f1": 0.5451, "specificity": 0.8425,
                "brier": 0.1357, "log_loss": 0.4325, "ece_10bin": 0.0115,
                "threshold": 0.2719772296953887, "n": 6000, "defaults": 1327,
                "default_rate": 1327 / 6000, "TN": 3937, "FP": 736, "FN": 554, "TP": 773,
            }
            hostile_attribute = '<img src="x" onerror="alert(1)">'
            metrics = {
                "primary_holdout_metrics": primary,
                "subgroup_gap_summary": [{
                    "scope": "adequately_supported_groups_only", "attribute": hostile_attribute,
                    "groups_compared": 2, "recall_gap": 0.01,
                    "specificity_gap": 0.02, "min_group_n": 300,
                }],
            }
            metrics_path = reports / "stage10_final_holdout_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            for filename in (
                "stage10_holdout_confusion_matrix.png",
                "stage10_holdout_precision_recall.png",
                "stage10_holdout_reliability.png",
                "stage11_impurity_importance.png",
                "stage11_permutation_importance.png",
            ):
                (reports / filename).write_bytes(b"synthetic aggregate figure")

            with (
                patch.object(dashboard_builder, "REPORTS", reports),
                patch.object(dashboard_builder, "DASHBOARD", dashboard),
                patch.object(dashboard_builder, "METRICS_PATH", metrics_path),
                patch.object(dashboard_builder, "GROUP_SUMMARY_PATH", summary),
                patch.object(dashboard_builder, "GROUP_SOURCE_PATH", reports / "missing-fallback.csv"),
                patch("sys.argv", ["build_dashboard.py"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                dashboard_builder.main()

            generated = (dashboard / "index.html").read_text(encoding="utf-8")
            subgroup_table = generated.split('<table id="subgroup-table">', 1)[1]
            subgroup_body = subgroup_table.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
            filter_select = generated.split('<select id="attribute-filter"', 1)[1].split("</select>", 1)[0]

            self.assertIn("SEX_CODE", subgroup_body)
            self.assertIn("300", subgroup_body)
            self.assertIn("60", subgroup_body)
            self.assertNotIn("AGE_BAND", subgroup_body)
            self.assertNotIn("EDUCATION_GROUP", subgroup_body)
            self.assertNotIn("MARRIAGE_GROUP", subgroup_body)
            # Treat each suppressed count as an exact HTML text token. The
            # surrounding angle brackets make these collision-resistant while
            # still detecting the count wherever it is rendered in the page.
            for suppressed_count in ("197", "40", "17", "283"):
                self.assertNotIn(
                    f">{suppressed_count}<",
                    generated,
                    msg=f"Suppressed subgroup count {suppressed_count} leaked into generated HTML",
                )
            self.assertNotIn("LOW_SUPPORT", generated)
            self.assertNotIn("AGE_BAND", filter_select)
            self.assertNotIn("EDUCATION_GROUP", filter_select)
            self.assertNotIn("MARRIAGE_GROUP", filter_select)
            for unsupported_metric in (
                "0.111", "0.112", "0.113", "0.114", "0.115",
                "0.211", "0.212", "0.213", "0.214", "0.215",
                "0.311", "0.312", "0.313", "0.314", "0.315",
            ):
                self.assertNotIn(unsupported_metric, generated)
            # Untrusted subgroup labels must be escaped in the generated HTML.
            self.assertNotIn(hostile_attribute, generated)
            self.assertIn(
                '&lt;img src=&quot;x&quot; onerror=&quot;alert(1)&quot;&gt;',
                generated,
            )
            self.assertIn("Final holdout metrics", generated)
            self.assertIn("UCI Machine Learning Repository", generated)


if __name__ == "__main__":
    unittest.main()

