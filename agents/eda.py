"""EDA Agent — exploratory data analysis with distributions and correlations."""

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


def build_eda_chain(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a Python data analyst.
Write ONLY valid Python code using matplotlib Agg backend (matplotlib.use('Agg') before pyplot).

The CSV path points to the CLEANED table from the previous step (same schema as raw, better quality).

Code must:
1. Load CSV: pd.read_csv(csv_path, on_bad_lines='skip')
2. If user_task asks a specific question, answer it with computed numbers/plots
3. EDA: skewness, IQR/Tukey outlier counts, correlations for numeric columns
4. Save distribution plots to outputs/distribution_<col>.png for key numeric columns (not every column if >15)
5. Save correlation heatmap to outputs/correlation_matrix.png
6. Save findings dict to outputs/eda_findings.json
7. Build a tidy summary table for downstream steps and save as outputs/eda_summary.csv
   (e.g. columns: metric, column_name, value — one row per metric per column where applicable)
8. Print findings as JSON last line: print(json.dumps(findings))

Output ONLY the Python code. No fences. No text.""",
            ),
            (
                "human",
                "CSV path: {csv_path}\nProfile: {profile}\nUser's question: {user_task}",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def agent_eda(mcp_message: dict, llm: Any = None) -> dict:
    logger.info("[EDA] Activated.")
    csv_path = mcp_message["content"]["csv_path"]
    profile = mcp_message["content"].get("profile", {})
    user_task = mcp_message["content"].get("user_task", "")

    if not llm:
        return create_mcp_message(
            "EDA", {"status": "error", "error": "No LLM provided"}
        )

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    chain = build_eda_chain(llm)
    try:
        raw_code = chain.invoke(
            {
                "csv_path": csv_path,
                "profile": str(profile),
                "user_task": user_task or "Perform general EDA on the dataset",
            }
        )
        code = clean_code(raw_code)
    except Exception as e:
        return create_mcp_message(
            "EDA", {"status": "error", "error": f"LLM generation failed: {e}"}
        )

    code_file = "experiments/eda_step_03.py"
    write_python_file(code, code_file)
    logger.info(f"[EDA] Saved code to {code_file}")

    run_result = run_python_file(code_file)

    if run_result["returncode"] != 0:
        return create_mcp_message(
            "EDA",
            {"status": "error", "code_file": code_file, "error": run_result["stderr"]},
        )

    findings = parse_json_output(run_result["stdout"])
    if not findings:
        findings = {"error": "Could not parse EDA output"}

    output_files = [
        "outputs/eda_findings.json",
        "outputs/eda_summary.csv",
        "outputs/correlation_matrix.png",
    ]
    for f in os.listdir("outputs"):
        if f.startswith("distribution_"):
            output_files.append(f"outputs/{f}")

    return create_mcp_message(
        "EDA",
        {
            "status": "success",
            "code_file": code_file,
            "findings": findings,
            "output_files": output_files,
        },
    )
