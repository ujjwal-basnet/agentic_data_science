"""Validator Agent — validates MCP outputs before passing to next agent."""

import os
import json
import logging
from typing import Any

from mcp import create_mcp_message

logger = logging.getLogger(__name__)


def agent_validator(mcp_message: dict, llm: Any = None) -> dict:
    logger.info("[Validator] Activated.")
    to_check = mcp_message["content"].get("to_check", {})
    source_agent = mcp_message["content"].get("source_agent", "Unknown")
    required_fields = mcp_message["content"].get(
        "required_fields", ["status", "code_file", "output_files"]
    )

    errors = []

    if not isinstance(to_check, dict):
        errors.append(f"to_check is not a dict: {type(to_check)}")
        return create_mcp_message(
            "Validator",
            {
                "status": "FAILED",
                "action": "retry",
                "checked_agent": source_agent,
                "errors": errors,
                "retry_instruction": "Return a valid MCP content dict.",
            },
        )

    if to_check.get("status") == "error":
        errors.append(
            f"Agent returned error status: {to_check.get('error', 'unknown')}"
        )

    for field in required_fields:
        if field not in to_check:
            errors.append(f"Missing required field: {field}")

    for path in to_check.get("output_files", []):
        if not os.path.exists(path):
            errors.append(f"Output file not found: {path}")

    content_str = json.dumps(to_check)
    if "traceback" in content_str.lower() or (
        "error" in content_str.lower() and "error" not in required_fields
    ):
        if "error" in to_check.get("status", "").lower():
            pass
        elif "traceback" in content_str.lower():
            errors.append("Traceback detected in output content.")

    if errors:
        retry_instruction = f"Fix the following issues: {'; '.join(errors)}"
        logger.warning(f"[Validator] FAILED for {source_agent}: {errors}")
        return create_mcp_message(
            "Validator",
            {
                "status": "FAILED",
                "action": "retry",
                "checked_agent": source_agent,
                "errors": errors,
                "retry_instruction": retry_instruction,
            },
        )

    logger.info(f"[Validator] PASSED for {source_agent}")
    return create_mcp_message(
        "Validator",
        {
            "status": "PASSED",
            "action": "forward",
            "checked_agent": source_agent,
            "message": "All fields present. All files exist. No errors detected.",
        },
    )
