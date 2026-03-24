"""Agent registry — registers all agents and provides capability descriptions."""

import importlib
from typing import Callable, Any


class AgentRegistry:
    def __init__(self):
        self._registry = {}

    def register(self, name: str, handler: Callable):
        self._registry[name] = handler

    def get_handler(self, agent_name: str, llm: Any = None) -> Callable:
        handler = self._registry.get(agent_name)
        if not handler:
            raise ValueError(f"Agent '{agent_name}' not found in registry.")
        if llm is not None:
            return lambda msg: handler(msg, llm=llm)
        return handler

    def get_capabilities_description(self) -> str:
        return """
1. AGENT: Profiler - Raw CSV profile (shape, dtypes, nulls, duplicates, describe); writes outputs/profile.json
2. AGENT: Cleaner - Cleaning using profile context; MUST write outputs/cleaned.csv and return cleaned_csv_path in JSON stdout
3. AGENT: EDA - Load cleaned CSV path; plots + outputs/eda_findings.json + outputs/eda_summary.csv (tidy table for tools)
4. AGENT: Statistics - Descriptive stats on cleaned CSV; outputs/statistics.json + outputs/statistics_summary.csv
5. AGENT: Hypothesis - scipy/statsmodels tests (not sklearn); outputs/hypothesis_results.json + outputs/hypothesis_summary.csv
6. AGENT: Report - Writes outputs/report.md, outputs/pipeline_manifest.csv, notebooks/analysis.ipynb from prior step outputs
7. AGENT: Validator - OPTIONAL in LLM-planned runs: input to_check (prior agent content dict), source_agent, required_fields; output action forward or retry with errors (executor_loop already handles retry)

Plan references: use $$STEP_N_OUTPUT$$ for full step content, or $$STEP_N_OUTPUT.cleaned_csv_path$$ for nested keys (dot path).
"""


def _load_agent(name: str):
    mod = importlib.import_module(f"agents.{name}")
    return getattr(mod, f"agent_{name}")


_registry_instance = None


def get_registry() -> AgentRegistry:
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = AgentRegistry()
        _registry_instance.register("Profiler", _load_agent("profiler"))
        _registry_instance.register("Cleaner", _load_agent("cleaner"))
        _registry_instance.register("EDA", _load_agent("eda"))
        _registry_instance.register("Statistics", _load_agent("statistics"))
        _registry_instance.register("Hypothesis", _load_agent("hypothesis"))
        _registry_instance.register("Report", _load_agent("report"))
        _registry_instance.register("Validator", _load_agent("validator"))
    return _registry_instance
