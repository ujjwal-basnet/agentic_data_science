"""CSV AI Analyst — Main Entry Point."""

import os
import sys
import logging
from typing import Optional

from mcp import create_mcp_message, log_mcp
from engine import executor_loop, planner
from registry import get_registry
from llm import get_llm
from cleanup import reset_workspace, recreate_directories

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL = "stepfun/step-3.5-flash:free"


def run_analysis(csv_path: str, llm, user_task: str = None, max_retries: int = 3):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    csv_path = os.path.abspath(csv_path)
    logger.info(f"Starting analysis on: {csv_path}")
    if user_task:
        logger.info(f"User task: {user_task}")

    recreate_directories()

    registry = get_registry()

    plan = _get_datascience_plan(csv_path, user_task)
    final, trace = executor_loop(plan, registry, llm, max_retries=max_retries)

    return final, trace


def _get_datascience_plan(csv_path: str, user_task: str = None):
    """Linear DS pipeline: raw profile → cleaned CSV → EDA → stats → tests → report.

    Downstream steps read the cleaned CSV via $$STEP_2_OUTPUT.cleaned_csv_path$$.
    Tabular summaries (eda_summary, statistics_summary, hypothesis_summary) are CSV for tooling.
    """
    user_task_val = user_task or ""

    return [
        {
            "step": 1,
            "agent": "Profiler",
            "input": {"csv_path": csv_path, "user_task": user_task_val},
        },
        {
            "step": 2,
            "agent": "Cleaner",
            "input": {
                "csv_path": csv_path,
                "profile": "$$STEP_1_OUTPUT$$",
                "user_task": user_task_val,
            },
        },
        {
            "step": 3,
            "agent": "EDA",
            "input": {
                "csv_path": "$$STEP_2_OUTPUT.cleaned_csv_path$$",
                "profile": "$$STEP_1_OUTPUT$$",
                "user_task": user_task_val,
            },
        },
        {
            "step": 4,
            "agent": "Statistics",
            "input": {
                "csv_path": "$$STEP_2_OUTPUT.cleaned_csv_path$$",
                "eda_findings": "$$STEP_3_OUTPUT$$",
                "user_task": user_task_val,
            },
        },
        {
            "step": 5,
            "agent": "Hypothesis",
            "input": {
                "csv_path": "$$STEP_2_OUTPUT.cleaned_csv_path$$",
                "eda_findings": "$$STEP_3_OUTPUT$$",
                "user_task": user_task_val,
            },
        },
        {
            "step": 6,
            "agent": "Report",
            "input": {
                "csv_path": csv_path,
                "cleaned_csv_path": "$$STEP_2_OUTPUT.cleaned_csv_path$$",
                "profiler_output": "$$STEP_1_OUTPUT$$",
                "cleaner_output": "$$STEP_2_OUTPUT$$",
                "eda_output": "$$STEP_3_OUTPUT$$",
                "stats_output": "$$STEP_4_OUTPUT$$",
                "hypothesis_output": "$$STEP_5_OUTPUT$$",
                "user_task": user_task_val,
            },
        },
    ]


def main():
    if len(sys.argv) < 2:
        csv_path = input("Enter CSV file path: ").strip()
        if not csv_path:
            print(
                "Usage: python main.py <csv_path> [--task 'your question'] [--model MODEL]"
            )
            sys.exit(1)
    else:
        csv_path = sys.argv[1]

    model_id = DEFAULT_MODEL
    user_task = None
    do_reset = True

    for i, arg in enumerate(sys.argv):
        if arg == "--model" and i + 1 < len(sys.argv):
            model_id = sys.argv[i + 1]
        if arg == "--task" and i + 1 < len(sys.argv):
            user_task = sys.argv[i + 1]
        if arg == "--no-reset":
            do_reset = False

    print("\n" + "=" * 50)
    print("CSV AI Analyst - Data Science Pipeline")
    print("=" * 50)

    if user_task:
        print(f"Task: {user_task}")

    if do_reset:
        print("\nResetting workspace from previous runs...")
        reset_workspace()
        recreate_directories()
        print()
    else:
        print("\nKeeping previous results (--no-reset)")
        print()

    recreate_directories()

    try:
        llm = get_llm(model=model_id)
        logger.info(f"Using OpenRouter LLM: {model_id}")
    except EnvironmentError as e:
        logger.error(str(e))
        sys.exit(1)

    try:
        final, trace = run_analysis(csv_path, llm, user_task=user_task)
        print(f"\n{'=' * 50}")
        print(f"Analysis Complete!")
        print(f"Status: {trace.status}")
        print(f"Duration: {trace.duration:.1f}s" if trace.duration else "")
        print("\nOutput files:")
        print("   Report: outputs/report.md")
        print("   Manifest (downstream CSV paths): outputs/pipeline_manifest.csv")
        print("   Cleaned data: outputs/cleaned.csv")
        print("   EDA summary CSV: outputs/eda_summary.csv")
        print("   Profile: outputs/profile.json")
        print("   Stats: outputs/statistics.json")
        print("   Charts: outputs/*.png")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
