"""Profiler Agent — generates and runs Python profiling code."""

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


def build_profiler_chain(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a Python data analyst.
Write ONLY valid Python code — no markdown, no explanation.
IMPORTANT: When saving to JSON, convert all pandas timestamps to strings using .isoformat() or str().
Code must:
1. Load CSV using pandas with: df = pd.read_csv(csv_path, on_bad_lines='skip')
2. Compute: shape, column dtypes, null_counts, duplicate_rows, describe stats
3. For date columns, try to parse but skip if fails
4. Convert ALL values to native Python types before JSON serialization:
   - Timestamps -> string using .isoformat() or str()
   - numpy types -> using .item() or int() / float()
5. Save results to outputs/profile.json
6. Print the profile as JSON (last line: print(json.dumps(result)))

Output ONLY the Python code. No fences. No text.""",
            ),
            ("human", "CSV path: {csv_path}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def agent_profiler(mcp_message: dict, llm: Any = None) -> dict:
    logger.info("[Profiler] Activated.")
    csv_path = mcp_message["content"]["csv_path"]

    if not llm:
        return create_mcp_message(
            "Profiler", {"status": "error", "error": "No LLM provided"}
        )

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    chain = build_profiler_chain(llm)
    try:
        raw_code = chain.invoke({"csv_path": csv_path})
        code = clean_code(raw_code)
    except Exception as e:
        return create_mcp_message(
            "Profiler", {"status": "error", "error": f"LLM generation failed: {e}"}
        )

    code_file = "experiments/profiler_step_01.py"
    write_python_file(code, code_file)
    logger.info(f"[Profiler] Saved code to {code_file}")

    run_result = run_python_file(code_file)

    if run_result["returncode"] != 0:
        return create_mcp_message(
            "Profiler",
            {"status": "error", "code_file": code_file, "error": run_result["stderr"]},
        )

    results = parse_json_output(run_result["stdout"])
    if not results:
        return create_mcp_message(
            "Profiler",
            {
                "status": "error",
                "code_file": code_file,
                "error": f"Could not parse output: {run_result['stdout']}",
            },
        )

    return create_mcp_message(
        "Profiler",
        {
            "status": "success",
            "code_file": code_file,
            "results": results,
            "output_files": ["outputs/profile.json"],
        },
    )
