"""Build a self-contained local HTML dashboard from aggregate project outputs.

This script does not read customer-level records or holdout predictions.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from artifact_guard import refuse_existing_outputs

REPORTS = ROOT / "reports"
DASHBOARD = ROOT / "dashboard"
METRICS_PATH = REPORTS / "stage10_final_holdout_metrics.json"
GROUP_SUMMARY_PATH = REPORTS / "stage10_holdout_subgroup_summary.csv"
GROUP_SOURCE_PATH = ROOT / "data" / "evaluation" / "stage10_holdout_subgroup_metrics.csv"

SAFE_GROUP_COLUMNS = [
    "attribute", "group", "n", "defaults", "default_rate",
    "precision", "recall", "specificity", "fpr", "f1", "support",
]

SOURCE_EXTRA_COLUMNS = [
    "nondefaults", "mean_predicted_risk", "selection_rate", "threshold",
    "accuracy", "balanced_accuracy", "average_precision", "roc_auc",
    "brier", "log_loss", "ece_10bin", "TN", "FP", "FN", "TP",
    "adequately_supported",
]
SOURCE_ALLOWED_COLUMNS = set(SAFE_GROUP_COLUMNS + SOURCE_EXTRA_COLUMNS)
IDENTIFIER_COLUMN_NAMES = {
    "id", "customerid", "clientid", "userid", "rowid", "accountid",
    "loanid", "borrowerid", "recordid", "memberid", "customernumber",
    "clientnumber", "accountnumber",
}


AGE_BANDS = {"21-29", "30-39", "40-49", "50-59", "60+"}
GROUP_LABELS = {
    "SEX_CODE": {"1", "2"},
    "EDUCATION_GROUP": {"1", "2", "3", "4", "undocumented", "missing"},
    "MARRIAGE_GROUP": {"1", "2", "3", "undocumented", "missing"},
    "AGE_BAND": AGE_BANDS,
    "SEX_X_AGE": {f"{sex} \u00d7 {age}" for sex in ("1", "2") for age in AGE_BANDS},
}


def validate_aggregate_rows(rows: list[dict]) -> list[dict]:
    """Validate group-level aggregate rows before they can enter the dashboard."""
    if not rows:
        raise ValueError("Aggregate subgroup summary is empty")
    seen: set[tuple[str, str]] = set()
    rate_columns = ["precision", "recall", "specificity", "fpr", "f1"]
    validated = []
    for row_number, row in enumerate(rows, start=2):
        if None in row:
            raise ValueError(f"Subgroup row {row_number} has unexpected extra values")
        attribute = str(row["attribute"]).strip()
        group = str(row["group"]).strip()
        if group not in GROUP_LABELS.get(attribute, ()) or row["group"] != group or row["attribute"] != attribute:
            raise ValueError(f"Subgroup row {row_number} has an invalid group-level key")
        key = (attribute, group)
        if key in seen:
            raise ValueError(f"Duplicate aggregate subgroup key: {key}")
        seen.add(key)
        try:
            n_value = float(row["n"])
            defaults_value = float(row["defaults"])
            default_rate = float(row["default_rate"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid count/default-rate field in subgroup row {row_number}") from exc
        if (not math.isfinite(n_value) or not math.isfinite(defaults_value)
            or n_value <= 0 or defaults_value < 0
            or int(n_value) != n_value or int(defaults_value) != defaults_value
            or defaults_value > n_value):
            raise ValueError(f"Invalid aggregate counts in subgroup row {row_number}")
        if (not math.isfinite(default_rate) or not 0 <= default_rate <= 1
            or not math.isclose(default_rate, defaults_value / n_value, rel_tol=0, abs_tol=5e-6)):
            raise ValueError(f"Invalid default rate in subgroup row {row_number}")
        for column in rate_columns:
            raw_value = str(row[column]).strip()
            if raw_value == "":
                continue
            try:
                value = float(raw_value)
            except ValueError as exc:
                raise ValueError(f"Invalid {column} in subgroup row {row_number}") from exc
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {column} in subgroup row {row_number}")
        if row["support"] not in {"adequate", "LOW_SUPPORT", "adequate descriptive support"}:
            raise ValueError(f"Invalid support flag in subgroup row {row_number}")
        # Keep support consistent with the thresholds used by the frozen subgroup audit.
        adequate = n_value >= 200 and defaults_value >= 20 and n_value - defaults_value >= 20
        if adequate != (row["support"] != "LOW_SUPPORT"):
            raise ValueError(f"Support flag disagrees with aggregate counts in subgroup row {row_number}")
        validated_row = {name: row[name] for name in SAFE_GROUP_COLUMNS}
        # Store validated integral counts as integers so downstream filtering and
        # rendering never need to parse decimal-formatted integer strings.
        validated_row["n"] = int(n_value)
        validated_row["defaults"] = int(defaults_value)
        validated.append(validated_row)
    return validated


def read_aggregate_subgroup_summary(path: Path, *, allow_extra_columns: bool = False) -> list[dict]:
    """Read and validate either the canonical summary or its aggregate fallback source."""
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        normalized_fields = [field.strip().lower() for field in fields]
        if len(normalized_fields) != len(set(normalized_fields)):
            raise ValueError("Aggregate subgroup input contains duplicate column names")
        identifier_tokens = {"id", "customer", "client", "user", "account", "member", "row", "record"}
        for field in normalized_fields:
            tokens = {token for token in re.split(r"[^a-z0-9]+", field) if token}
            if tokens & identifier_tokens or "".join(re.findall(r"[a-z0-9]+", field)) in IDENTIFIER_COLUMN_NAMES:
                raise ValueError("Refusing subgroup input containing customer/row identifiers")
        missing = [name for name in SAFE_GROUP_COLUMNS if name not in fields]
        if missing:
            raise ValueError(f"Aggregate subgroup file is missing columns: {missing}")
        if allow_extra_columns:
            unexpected = [name for name in fields if name not in SOURCE_ALLOWED_COLUMNS]
            if unexpected:
                raise ValueError(f"Aggregate source contains unexpected columns: {unexpected}")
        elif fields != SAFE_GROUP_COLUMNS:
            raise ValueError("Existing aggregate subgroup summary must use the exact safe column allowlist")
        rows = []
        for row in reader:
            if None in row:
                raise ValueError("Aggregate subgroup input contains malformed extra values")
            rows.append({name: row[name] for name in SAFE_GROUP_COLUMNS})
    return validate_aggregate_rows(rows)


def ensure_aggregate_subgroup_summary() -> list[dict]:
    # Both the canonical file and fallback source pass the same validator.
    if GROUP_SUMMARY_PATH.is_file():
        return read_aggregate_subgroup_summary(GROUP_SUMMARY_PATH)
    if not GROUP_SOURCE_PATH.is_file():
        raise FileNotFoundError(
            "Aggregate subgroup summary is missing. Expected the aggregate source "
            f"at {GROUP_SOURCE_PATH}."
        )
    rows = read_aggregate_subgroup_summary(GROUP_SOURCE_PATH, allow_extra_columns=True)
    GROUP_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GROUP_SUMMARY_PATH.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAFE_GROUP_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created aggregate-only subgroup summary: {GROUP_SUMMARY_PATH}")
    return rows

def image_data(path: Path, alt: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Dashboard image is missing: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<img src="data:image/png;base64,{encoded}" '
        f'alt="{html.escape(alt, quote=True)}" loading="lazy">'
    )


def fmt(value: float, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    return f"{number:.{digits}f}"


def html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(value)}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def supported_group_rows(rows: list[dict]) -> list[dict]:
    """Return only groups meeting the frozen minimum-support count thresholds."""
    return [
        row for row in rows
        if int(row["n"]) >= 200
        and int(row["defaults"]) >= 20
        and int(row["n"]) - int(row["defaults"]) >= 20
    ]


def render_subgroup_table(rows: list[dict]) -> tuple[str, str]:
    """Render only supported rows and filters derived from those same rows."""
    attributes = sorted({row["attribute"] for row in rows})
    options = "<option value='all'>All attributes</option>" + "".join(
        f"<option value='{html.escape(attribute, quote=True)}'>{html.escape(attribute)}</option>"
        for attribute in attributes
    )
    rendered_rows = []
    for row in rows:
        cells = [
            html.escape(str(row["attribute"])),
            html.escape(str(row["group"])),
            f"{int(row['n']):,}",
            f"{int(row['defaults']):,}",
            fmt(row["default_rate"], 3),
            fmt(row["precision"], 3),
            fmt(row["recall"], 3),
            fmt(row["specificity"], 3),
            fmt(row["fpr"], 3),
            fmt(row["f1"], 3),
            f"<span class='support-ok'>{html.escape(str(row['support']))}</span>",
        ]
        rendered_rows.append(
            f"<tr data-attribute='{html.escape(str(row['attribute']), quote=True)}'>"
            + "".join(f"<td>{cell}</td>" for cell in cells)
            + "</tr>"
        )
    return options, "".join(rendered_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Intentionally replace the existing local dashboard HTML.",
    )
    args = parser.parse_args()
    output = DASHBOARD / "index.html"
    refuse_existing_outputs([output], overwrite=args.overwrite)

    if not METRICS_PATH.is_file():
        raise FileNotFoundError(f"Aggregate Stage 10 metrics missing: {METRICS_PATH}")
    group_rows_raw = ensure_aggregate_subgroup_summary()

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    primary = metrics["primary_holdout_metrics"]
    gaps = [
        row for row in metrics.get("subgroup_gap_summary", [])
        if row.get("scope") == "adequately_supported_groups_only"
    ]

    cards = [
        ("Average precision", primary["average_precision"]),
        ("ROC-AUC", primary["roc_auc"]),
        ("Precision", primary["precision"]),
        ("Recall", primary["recall"]),
        ("F1", primary["f1"]),
        ("Specificity", primary["specificity"]),
        ("Brier score", primary["brier"]),
        ("Log loss", primary["log_loss"]),
        ("ECE · 10 bins", primary["ece_10bin"]),
    ]
    card_html = "".join(
        f"<article class='metric'><span>{html.escape(label)}</span><strong>{fmt(value)}</strong></article>"
        for label, value in cards
    )

    confusion_rows = [
        ["Actual nondefault", f"{int(primary['TN']):,}", f"{int(primary['FP']):,}"],
        ["Actual default", f"{int(primary['FN']):,}", f"{int(primary['TP']):,}"],
    ]
    confusion_html = html_table(
        ["Actual class", "Predicted nondefault", "Predicted default"],
        confusion_rows,
    )

    gap_rows = [
        [
            html.escape(str(row["attribute"])),
            str(int(row["groups_compared"])),
            fmt(row["recall_gap"]),
            fmt(row["specificity_gap"]),
            f"{int(row['min_group_n']):,}",
        ]
        for row in gaps
    ]
    gap_html = html_table(
        ["Attribute", "Supported groups", "Recall gap", "Specificity gap", "Smallest group n"],
        gap_rows,
    )

    # Counts are validated before this filter; never trust a support label alone.
    group_rows = supported_group_rows(group_rows_raw)
    options, subgroup_table_html = render_subgroup_table(group_rows)

    confusion_img = image_data(REPORTS / "stage10_holdout_confusion_matrix.png", "Final holdout confusion matrix")
    pr_img = image_data(REPORTS / "stage10_holdout_precision_recall.png", "Final holdout precision recall curve")
    calibration_img = image_data(REPORTS / "stage10_holdout_reliability.png", "Final holdout reliability diagram")
    impurity_img = image_data(REPORTS / "stage11_impurity_importance.png", "Random Forest impurity importance")
    permutation_img = image_data(REPORTS / "stage11_permutation_importance.png", "Grouped-fold permutation importance")

    threshold = float(primary["threshold"])
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Credit Default Prediction — Results Dashboard</title>
<style>
:root {{ color-scheme: light; --ink:#172033; --muted:#596579; --line:#d9e0ea; --panel:#ffffff; --bg:#f4f6fa; --accent:#2357a5; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.55 Segoe UI,Arial,sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:34px 22px 64px; }}
header {{ padding:28px; border-radius:18px; background:#14233d; color:white; }}
header p {{ color:#d4deed; max-width:820px; margin-bottom:0; }}
h1 {{ margin:0 0 8px; font-size:clamp(1.7rem,4vw,2.5rem); }}
h2 {{ margin:36px 0 14px; font-size:1.35rem; }}
h3 {{ margin:0 0 12px; font-size:1.05rem; }}
.muted {{ color:var(--muted); }}
.notice {{ margin-top:18px; padding:13px 16px; border-left:4px solid #c48b21; background:#fff8e8; border-radius:8px; color:#49391a; }}
.metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:12px; margin-top:20px; }}
.metric,.panel {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px; }}
.metric span {{ display:block; color:var(--muted); font-size:.86rem; }}
.metric strong {{ display:block; margin-top:5px; font-size:1.55rem; font-variant-numeric:tabular-nums; }}
.two-col {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; }}
figure {{ margin:0; }}
figure img {{ width:100%; height:auto; display:block; }}
figcaption {{ color:var(--muted); font-size:.86rem; margin-top:8px; }}
.table-wrap {{ overflow-x:auto; border:1px solid var(--line); border-radius:12px; background:white; }}
table {{ border-collapse:collapse; width:100%; min-width:680px; font-variant-numeric:tabular-nums; }}
th,td {{ text-align:left; padding:9px 11px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th {{ background:#edf1f7; font-weight:650; }}
tr:last-child td {{ border-bottom:0; }}
.support-ok {{ color:#245c3a; }}
.controls {{ display:flex; gap:12px; align-items:center; margin:12px 0; flex-wrap:wrap; }}
select {{ padding:8px 10px; border:1px solid var(--line); border-radius:8px; background:white; }}
ul {{ padding-left:22px; }}
footer {{ margin-top:40px; padding-top:18px; border-top:1px solid var(--line); color:var(--muted); font-size:.9rem; }}
@media(max-width:600px) {{ main {{ padding:18px 12px 40px; }} header {{ padding:21px; }} }}
</style>
</head>
<body><main>
<header>
<h1>Credit Default Prediction</h1>
<div>Final model: Random Forest + sigmoid calibration</div>
<p>Aggregate results from the one-time Stage 10 evaluation of 6,000 reserved customers, plus training-only Stage 11 feature-importance diagnostics. This page contains no customer-level records.</p>
<div class="notice">Educational research project only — not a production credit-scoring, underwriting or lending decision system. The final holdout was evaluated once and was not re-scored to build this dashboard.</div>
</header>

<h2>Final holdout metrics</h2>
<div class="metrics">{card_html}</div>
<p class="muted">Holdout n={int(primary['n']):,}; defaults={int(primary['defaults']):,} ({fmt(primary['default_rate']*100,2)}%); frozen threshold={threshold:.12f}. Metrics are measured holdout results, not cross-validation estimates.</p>

<h2>Classification outcomes</h2>
<div class="two-col">
<section class="panel"><h3>Confusion matrix counts</h3>{confusion_html}<p class="muted">TP={int(primary['TP']):,}; FP={int(primary['FP']):,}; TN={int(primary['TN']):,}; FN={int(primary['FN']):,}.</p></section>
<figure class="panel"><h3>Saved confusion matrix figure</h3>{confusion_img}</figure>
</div>

<h2>Ranking and calibration</h2>
<div class="two-col">
<figure class="panel"><h3>Precision–recall curve</h3>{pr_img}<figcaption>Saved Stage 10 figure. Average precision={fmt(primary['average_precision'])}.</figcaption></figure>
<figure class="panel"><h3>Reliability diagram</h3>{calibration_img}<figcaption>Saved Stage 10 figure. Brier={fmt(primary['brier'])}; log loss={fmt(primary['log_loss'])}; ECE={fmt(primary['ece_10bin'])}.</figcaption></figure>
</div>

<h2>Feature importance</h2>
<p class="muted">Both views use the 19 original financial predictors. Impurity importance aggregates the 85 transformed columns to their original input variables. Permutation importance uses untouched training-validation folds and average-precision decrease. Neither method establishes causality.</p>
<div class="two-col">
<figure class="panel"><h3>Impurity-based importance</h3>{impurity_img}</figure>
<figure class="panel"><h3>Permutation importance</h3>{permutation_img}</figure>
</div>

<h2>Subgroup diagnostics</h2>
<p class="muted">Same frozen threshold across groups. Only groups meeting the minimum support thresholds are displayed; all other subgroup rows are omitted.</p>
{gap_html}
<div class="controls">
<label for="attribute-filter">Filter subgroup attribute:</label>
<select id="attribute-filter" onchange="filterGroups()">{options}</select>
</div>
<div class="table-wrap"><table id="subgroup-table">
<thead><tr><th>Attribute</th><th>Group</th><th>n</th><th>Defaults</th><th>Default rate</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>FPR</th><th>F1</th><th>Support</th></tr></thead>
<tbody>{subgroup_table_html}</tbody></table></div>

<h2>Interpretation and limitations</h2>
<ul>
<li>The data represent a single historical Taiwan cohort from 2005; external and temporal generalization are unknown.</li>
<li>The final holdout is a random stratified customer split, not a time-forward test.</li>
<li>Demographic variables were excluded from predictors but financial-history variables may act as proxies.</li>
<li>Age-band and sex-by-age recall gaps among adequately supported groups warrant attention. These diagnostics are not legal fairness certification.</li>
<li>The F1-selected threshold is an analytical choice; no validated business cost matrix or lending policy was supplied.</li>
<li>Feature importance is descriptive, sensitive to correlated predictors and not causal.</li>
<li>No production monitoring, independent external validation, legal review or deployment approval has been completed.</li>
</ul>

<footer>
<p>Sources: reports/stage10_final_holdout_metrics.json; reports/stage10_holdout_subgroup_summary.csv; saved Stage 10 and Stage 11 figures.</p>
<p>Generated locally by dashboard/build_dashboard.py. No external scripts, hosted services, customer-level records or third-party dashboard packages are used.</p>
<p>Dataset attribution: Yeh, I. C. (2009), <em>Default of Credit Card Clients</em>, UCI Machine Learning Repository. DOI: <a href="https://doi.org/10.24432/C55S3H">https://doi.org/10.24432/C55S3H</a>. Licensed under <a href="https://creativecommons.org/licenses/by/4.0/">Creative Commons Attribution 4.0 International (CC BY 4.0)</a>. This project transformed, processed, and analyzed the original dataset; changes include feature selection, preprocessing, data partitioning, model fitting, calibration, and aggregate analysis. This project is not endorsed by UCI or the original dataset authors.</p>
</footer>
</main>
<script>
function filterGroups() {{
  const selected = document.getElementById('attribute-filter').value;
  document.querySelectorAll('#subgroup-table tbody tr').forEach(row => {{
    row.hidden = selected !== 'all' && row.dataset.attribute !== selected;
  }});
}}
</script>
</body></html>
"""
    output = DASHBOARD / "index.html"
    output.write_text(page, encoding="utf-8", newline="\n")
    print(f"Dashboard created: {output}")
    print(f"Supported subgroup rows rendered: {len(group_rows)}")
    print(f"HTML size: {output.stat().st_size:,} bytes")
    print("Customer-level records read: 0")


if __name__ == "__main__":
    main()
