"""File writing utilities for saving generated code."""

import os
import sys
import json
import subprocess
import nbformat
import re


def write_python_file(code: str, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(code)
    return path


def write_notebook(code_cells: list, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    cells = [
        nbformat.v4.new_markdown_cell(
            "# CSV AI Analysis\n\n> Every cell was generated and executed by the agent pipeline."
        )
    ]
    for code in code_cells:
        cells.append(nbformat.v4.new_code_cell(code))
    nb.cells = cells
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    return path


def run_python_file(path: str, timeout: int = 120, max_retries: int = 3) -> dict:
    """Run Python file using the current Python (venv).

    Uses sys.executable to ensure the same Python interpreter is used,
    which allows access to all installed packages in the venv.
    """
    python_exec = sys.executable

    last_error = None
    for attempt in range(max_retries):
        result = subprocess.run(
            [python_exec, path], capture_output=True, text=True, timeout=timeout
        )

        # Check for errors
        if result.returncode != 0:
            last_error = result.stderr

            # Check if it's a module import error
            if "ModuleNotFoundError" in result.stderr:
                print(f"[file_writer] ModuleNotFoundError detected, attempting fix...")

                # Try to fix the error
                fix_result = _auto_install_missing_module(result.stderr)

                if fix_result["status"] == "fixed":
                    print(f"[file_writer] Auto-installed: {fix_result['installed']}")
                    continue  # Retry the code execution
                else:
                    print(
                        f"[file_writer] Could not auto-fix: {fix_result.get('error', 'Unknown')}"
                    )
                    break
            else:
                # Other errors - return immediately
                break
        else:
            # Success - return result
            return {
                "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip(),
                "returncode": result.returncode,
            }

    # Return the final result (with error)
    return {
        "stdout": "",
        "stderr": last_error or "Max retries exceeded",
        "returncode": 1,
    }


def _auto_install_missing_module(error_msg: str) -> dict:
    """Try to automatically install missing modules.

    Args:
        error_msg: The error message from the failed execution

    Returns:
        dict with status: "fixed" or "failed"
    """
    try:
        # Import here to avoid circular imports
        from agents.error_solver import solve_module_error

        return solve_module_error(error_msg)
    except Exception as e:
        return {"status": "failed", "error": str(e)}


def parse_json_output(stdout: str) -> dict:
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        lines = stdout.strip().split("\n")
        for line in reversed(lines):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {}
