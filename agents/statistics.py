"""Statistics Agent - Detailed statistical analysis."""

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


def build_statistics_chain(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a Python statistical analysis expert.
Write ONLY valid Python code using scipy and statsmodels (no sklearn).

The csv_path is the CLEANED dataset.

Code must:
1. Load CSV using pandas
2. Detailed stats per numeric column: mean, median, std, variance, skew, kurtosis, percentiles 5/25/50/75/95
3. Categorical columns: value counts top categories, cardinality
4. Save full results to outputs/statistics.json
5. Save a flat CSV for downstream tools: outputs/statistics_summary.csv
   (columns: column_name, stat_name, value — use string value column)
6. Print results as JSON (last line: print(json.dumps(result)))

Output ONLY the Python code. No fences. No text.""",
            ),
            (
                "human",
                "CSV path: {csv_path}\nEDA findings: {eda_findings}\nUser task: {user_task}",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def agent_statistics(mcp_message: dict, llm: Any = None) -> dict:
    logger.info("[Statistics] Activated.")
    csv_path = mcp_message["content"]["csv_path"]
    eda_findings = mcp_message["content"].get("eda_findings", {})
    user_task = mcp_message["content"].get("user_task", "")

    if not llm:
        return create_mcp_message(
            "Statistics", {"status": "error", "error": "No LLM provided"}
        )

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    chain = build_statistics_chain(llm)
    try:
        raw_code = chain.invoke(
            {
                "csv_path": csv_path,
                "eda_findings": str(eda_findings),
                "user_task": user_task,
            }
        )
        code = clean_code(raw_code)
    except Exception as e:
        return create_mcp_message(
            "Statistics", {"status": "error", "error": f"LLM generation failed: {e}"}
        )

    code_file = "experiments/statistics_step_04.py"
    write_python_file(code, code_file)
    logger.info(f"[Statistics] Saved code to {code_file}")

    run_result = run_python_file(code_file)

    if run_result["returncode"] != 0:
        return create_mcp_message(
            "Statistics",
            {"status": "error", "code_file": code_file, "error": run_result["stderr"]},
        )

    results = parse_json_output(run_result["stdout"])
    if not results:
        results = {"note": "Statistics analysis completed but no parseable output"}

    return create_mcp_message(
        "Statistics",
        {
            "status": "success",
            "code_file": code_file,
            "results": results,
            "output_files": ["outputs/statistics.json", "outputs/statistics_summary.csv"],
        },
    )
