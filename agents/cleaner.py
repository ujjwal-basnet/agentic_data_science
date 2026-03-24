"""Cleaner Agent - Data cleaning and preprocessing."""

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


def build_cleaner_chain(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a Python data cleaning expert.
Write ONLY valid Python code to clean and preprocess the CSV data.
Code must:
1. Load CSV using pandas (use on_bad_lines='skip' if appropriate)
2. Handle missing values (drop, fill, or flag) per best practices
3. Remove duplicates
4. Fix data types (dates, numbers, categories)
5. Save the cleaned dataframe with: df.to_csv('outputs/cleaned.csv', index=False)
6. Save a short cleaning summary to outputs/cleaner_summary.json
7. Print JSON as the LAST line with keys including:
   - cleaned_csv_path: absolute path to outputs/cleaned.csv (use os.path.abspath)
   - rows_after, rows_before, columns, notes (optional)
   Example: print(json.dumps({"cleaned_csv_path": os.path.abspath("outputs/cleaned.csv"), ...}))

Output ONLY the Python code. No fences. No text.""",
            ),
            (
                "human",
                "CSV path: {csv_path}\nProfile (from Profiler): {profile}\nUser task: {user_task}",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def agent_cleaner(mcp_message: dict, llm: Any = None) -> dict:
    logger.info("[Cleaner] Activated.")
    csv_path = mcp_message["content"]["csv_path"]
    user_task = mcp_message["content"].get("user_task", "")
    profile = mcp_message["content"].get("profile", {})

    if not llm:
        return create_mcp_message(
            "Cleaner", {"status": "error", "error": "No LLM provided"}
        )

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    chain = build_cleaner_chain(llm)
    try:
        raw_code = chain.invoke(
            {
                "csv_path": csv_path,
                "user_task": user_task,
                "profile": str(profile)[:12000],
            }
        )
        code = clean_code(raw_code)
    except Exception as e:
        return create_mcp_message(
            "Cleaner", {"status": "error", "error": f"LLM generation failed: {e}"}
        )

    code_file = "experiments/cleaner_step_02.py"
    write_python_file(code, code_file)
    logger.info(f"[Cleaner] Saved code to {code_file}")

    run_result = run_python_file(code_file)

    if run_result["returncode"] != 0:
        return create_mcp_message(
            "Cleaner",
            {"status": "error", "code_file": code_file, "error": run_result["stderr"]},
        )

    results = parse_json_output(run_result["stdout"])
    if not results:
        results = {"note": "Cleaning completed but no parseable output"}

    cleaned_csv_path = results.get("cleaned_csv_path")
    if not cleaned_csv_path:
        cleaned_csv_path = os.path.abspath("outputs/cleaned.csv")
    if not os.path.isfile(cleaned_csv_path):
        return create_mcp_message(
            "Cleaner",
            {
                "status": "error",
                "code_file": code_file,
                "error": f"cleaned CSV not found at {cleaned_csv_path}; generated code must save outputs/cleaned.csv",
            },
        )

    return create_mcp_message(
        "Cleaner",
        {
            "status": "success",
            "code_file": code_file,
            "results": results,
            "cleaned_csv_path": cleaned_csv_path,
            "output_files": [
                "outputs/cleaned.csv",
                "outputs/cleaner_summary.json",
            ],
        },
    )
