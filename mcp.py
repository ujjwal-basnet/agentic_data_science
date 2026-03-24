"""MCP Protocol helpers."""

import json
from datetime import datetime
from typing import Any


def create_mcp_message(sender: str, content: dict, metadata: dict = None) -> dict:
    return {
        "protocol_version": "1.0 (CSV AI)",
        "sender": sender,
        "content": content,
        "metadata": metadata or {"timestamp": datetime.now().isoformat()},
    }


def log_mcp(message: dict, log_path: str = "mcp_log.jsonl"):
    with open(log_path, "a") as f:
        f.write(json.dumps(message) + "\n")


def resolve_dependencies(input_params: dict, state: dict) -> dict:
    import copy

    resolved = copy.deepcopy(input_params)

    def resolve(value):
        if isinstance(value, str) and value.startswith("$$") and value.endswith("$$"):
            ref_key = value[2:-2]
            if ref_key in state:
                return state[ref_key]
            if "." in ref_key:
                parts = ref_key.split(".")
                base = parts[0]
                if base not in state:
                    raise ValueError(f"Reference {base} not in state.")
                obj = state[base]
                for part in parts[1:]:
                    if isinstance(obj, dict) and part in obj:
                        obj = obj[part]
                    else:
                        raise ValueError(
                            f"Cannot resolve $${ref_key}$$: missing or invalid key {part!r}"
                        )
                return obj
            raise ValueError(f"Reference {ref_key} not in state.")
        elif isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [resolve(v) for v in value]
        return value

    return resolve(resolved)
