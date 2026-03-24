"""Report Agent — compiles findings into report.md and pipeline_manifest.csv."""

import os
import csv
import json
import logging
from datetime import datetime
from typing import Any

from mcp import create_mcp_message
from file_writer import write_notebook

logger = logging.getLogger(__name__)


def _write_pipeline_manifest(rows: list[dict], path: str = "outputs/pipeline_manifest.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ["stage", "format", "path", "role"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def agent_report(mcp_message: dict, llm: Any = None) -> dict:
    logger.info("[Report] Activated.")
    content = mcp_message["content"]
    profiler_output = content.get("profiler_output", {})
    cleaner_output = content.get("cleaner_output", {})
    eda_output = content.get("eda_output", {})
    stats_output = content.get("stats_output", {})
    hypothesis_output = content.get("hypothesis_output", {})
    csv_path = content.get("csv_path", "unknown")
    cleaned_csv_path = content.get("cleaned_csv_path", "")
    user_task = content.get("user_task", "")

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    profiler_code = profiler_output.get("code_file", "experiments/profiler_step_01.py")
    cleaner_code = cleaner_output.get("code_file", "experiments/cleaner_step_02.py")
    eda_code = eda_output.get("code_file", "experiments/eda_step_03.py")
    stats_code = stats_output.get("code_file", "experiments/statistics_step_04.py")
    hypothesis_code = hypothesis_output.get(
        "code_file", "experiments/hypothesis_step_05.py"
    )

    profiler_results = profiler_output.get("results", {})
    eda_findings = eda_output.get("findings", {})
    stats_results = stats_output.get("results", {})
    hypothesis_results = hypothesis_output.get("results", {})

    report = f"""# CSV Data Science Report

**Generated:** {ts}  
**Source CSV:** {csv_path}  
**Cleaned CSV (downstream):** {cleaned_csv_path or "outputs/cleaned.csv"}
"""

    if user_task:
        report += f"""
**User question / task:** {user_task}
"""

    report += f"""

---

## 1. Data overview

*Profiler — see `{profiler_code}`*
"""

    if profiler_results:
        shape = profiler_results.get("shape", [0, 0])
        columns = profiler_results.get("dtypes", profiler_results.get("columns", {}))
        report += f"- **Shape:** {shape[0]} rows × {shape[1]} columns\n"
        report += f"- **Columns:** {', '.join(str(c) for c in list(columns.keys())[:80])}"
        if len(columns) > 80:
            report += " …"
        report += "\n"

    report += f"""

---

## 2. Cleaning

*Cleaner — see `{cleaner_code}`*

- **Cleaned table:** `{cleaned_csv_path or "outputs/cleaned.csv"}`
"""

    cleaner_res = cleaner_output.get("results", {})
    if cleaner_res:
        report += f"- **Cleaner summary:** `{json.dumps(cleaner_res, default=str)[:800]}...`\n" if len(
            json.dumps(cleaner_res, default=str)
        ) > 800 else f"- **Cleaner summary:** `{cleaner_res}`\n"

    report += f"""

---

## 3. EDA

*EDA — see `{eda_code}`*
"""

    if eda_findings:
        if isinstance(eda_findings, dict):
            for key, value in eda_findings.items():
                if key in ["answer", "result", "summary", "conclusion"]:
                    report += f"**{key}:** {value}\n\n"
            report += "### Details\n\n"
            for key, value in eda_findings.items():
                if key not in ["answer", "result", "summary", "conclusion"]:
                    report += f"- **{key}:** {value}\n"
        report += "\n"
    report += "- **Tidy EDA CSV for tools:** `outputs/eda_summary.csv`\n"

    report += f"""

---

## 4. Descriptive statistics

*Statistics — see `{stats_code}`*
"""

    if stats_results:
        snippet = json.dumps(stats_results, default=str)
        report += f"```json\n{snippet[:4000]}\n```\n" if len(snippet) > 4000 else f"```json\n{snippet}\n```\n"
    report += "- **Flat stats CSV:** `outputs/statistics_summary.csv`\n"

    report += f"""

---

## 5. Hypothesis tests

*Hypothesis — see `{hypothesis_code}`*
"""

    if hypothesis_results and isinstance(hypothesis_results, dict):
        for name, res in hypothesis_results.items():
            if isinstance(res, dict):
                report += f"### {name}\n"
                for k, v in res.items():
                    report += f"- **{k}:** {v}\n"
                report += "\n"
    report += "- **Tests CSV:** `outputs/hypothesis_summary.csv`\n"

    report += """---

## 6. Reproducibility

> Every numeric claim should map to a saved script under `experiments/` and outputs under `outputs/`.
> Downstream jobs should read `outputs/pipeline_manifest.csv` for file roles.

---

*Report generated by CSV AI Analyst (data-science pipeline).*
"""

    report_path = "outputs/report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info(f"[Report] Saved to {report_path}")

    manifest_rows = [
        {
            "stage": "profiler",
            "format": "json",
            "path": "outputs/profile.json",
            "role": "raw_profile",
        },
        {
            "stage": "cleaner",
            "format": "csv",
            "path": cleaned_csv_path or "outputs/cleaned.csv",
            "role": "cleaned_dataset",
        },
        {
            "stage": "eda",
            "format": "json",
            "path": "outputs/eda_findings.json",
            "role": "eda_structured",
        },
        {
            "stage": "eda",
            "format": "csv",
            "path": "outputs/eda_summary.csv",
            "role": "eda_downstream",
        },
        {
            "stage": "statistics",
            "format": "json",
            "path": "outputs/statistics.json",
            "role": "stats_full",
        },
        {
            "stage": "statistics",
            "format": "csv",
            "path": "outputs/statistics_summary.csv",
            "role": "stats_downstream",
        },
        {
            "stage": "hypothesis",
            "format": "json",
            "path": "outputs/hypothesis_results.json",
            "role": "tests_full",
        },
        {
            "stage": "hypothesis",
            "format": "csv",
            "path": "outputs/hypothesis_summary.csv",
            "role": "tests_downstream",
        },
        {
            "stage": "report",
            "format": "markdown",
            "path": "outputs/report.md",
            "role": "human_report",
        },
    ]
    _write_pipeline_manifest(manifest_rows)

    nb_paths = [
        profiler_code,
        cleaner_code,
        eda_code,
        stats_code,
        hypothesis_code,
    ]
    code_cells = []
    for p in nb_paths:
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as nf:
                code_cells.append(nf.read())
    if code_cells:
        write_notebook(code_cells, "notebooks/analysis.ipynb")

    return create_mcp_message(
        "Report",
        {
            "status": "success",
            "code_file": "experiments/report_step_06.py",
            "report_path": report_path,
            "output_files": [
                report_path,
                "outputs/pipeline_manifest.csv",
                "notebooks/analysis.ipynb",
            ],
        },
    )
