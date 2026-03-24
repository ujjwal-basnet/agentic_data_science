"""Hypothesis Agent — statistical tests and hypothesis validation."""

import os
import json
import logging
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from mcp import create_mcp_message
from file_writer import write_python_file, run_python_file, parse_json_output
from llm import clean_code

logger = logging.getLogger(__name__)


HYPOTHESIS_SYSTEM_PROMPT = """You are a Python data analyst specializing in statistical hypothesis testing.
Write ONLY valid Python code using scipy and statsmodels.

The EDA findings will be passed as a dict with these possible keys:
- skewness: dict of column -> skewness value
- outliers: dict of column -> outlier count
- correlation_matrix: dict of dicts

Code must:
1. Load CSV using pandas
2. Run appropriate statistical tests:
   - Shapiro-Wilk or K-S test for normality on numeric columns
   - Pearson or Spearman correlation between numeric columns
   - ANOVA or Kruskal-Wallis for comparing groups (e.g., by region or product)
   - t-test for comparing two groups
3. Convert ALL numpy/pandas types to native Python types:
   - float() for floats
   - int() for integers  
   - bool() for booleans
   - str() for strings
4. Save results to outputs/hypothesis_results.json
5. Save a flat CSV for downstream: outputs/hypothesis_summary.csv (test_name, metric, value)
6. Print results as JSON (last line: print(json.dumps(results)))

IMPORTANT: Use native Python types. Example:
    result["p_value"] = float(p_value)
    result["significant"] = bool(p_value < 0.05)

Output ONLY the Python code. No fences. No text."""


def build_hypothesis_chain(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", HYPOTHESIS_SYSTEM_PROMPT),
            (
                "human",
                "CSV path: {csv_path}\nEDA findings: {eda_findings}\nUser task: {user_task}",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def agent_hypothesis(mcp_message: dict, llm: Any = None) -> dict:
    logger.info("[Hypothesis] Activated.")
    csv_path = mcp_message["content"]["csv_path"]
    user_task = mcp_message["content"].get("user_task", "")
    eda_content = mcp_message["content"].get("eda_findings", {})

    if isinstance(eda_content, dict) and "findings" in eda_content:
        eda_findings = eda_content["findings"]
    elif isinstance(eda_content, dict) and "skewness" in eda_content:
        eda_findings = eda_content
    else:
        eda_findings = {}

    if not llm:
        return create_mcp_message(
            "Hypothesis", {"status": "error", "error": "No LLM provided"}
        )

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    chain = build_hypothesis_chain(llm)
    try:
        raw_code = chain.invoke(
            {
                "csv_path": csv_path,
                "eda_findings": json.dumps(eda_findings, indent=2),
                "user_task": user_task or "Run appropriate tests for this dataset.",
            }
        )
        code = clean_code(raw_code)
    except Exception as e:
        return create_mcp_message(
            "Hypothesis", {"status": "error", "error": f"LLM generation failed: {e}"}
        )

    code_file = "experiments/hypothesis_step_05.py"
    write_python_file(code, code_file)
    logger.info(f"[Hypothesis] Saved code to {code_file}")

    run_result = run_python_file(code_file)

    if run_result["returncode"] != 0:
        return create_mcp_message(
            "Hypothesis",
            {"status": "error", "code_file": code_file, "error": run_result["stderr"]},
        )

    results = parse_json_output(run_result["stdout"])

    if not results:
        results = {
            "note": "No parseable hypothesis test results. Check generated code."
        }

    return create_mcp_message(
        "Hypothesis",
        {
            "status": "success",
            "code_file": code_file,
            "results": results,
            "output_files": [
                "outputs/hypothesis_results.json",
                "outputs/hypothesis_summary.csv",
            ],
        },
    )
