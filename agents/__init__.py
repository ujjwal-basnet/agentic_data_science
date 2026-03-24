"""Agents package."""

from .profiler import agent_profiler
from .eda import agent_eda
from .hypothesis import agent_hypothesis
from .validator import agent_validator
from .report import agent_report

# Error handling and web search modules (not agents but utilities)
from .web_search import web_search, search_python_package
from .error_solver import solve_module_error

__all__ = [
    "agent_profiler",
    "agent_eda",
    "agent_hypothesis",
    "agent_validator",
    "agent_report",
    "web_search",
    "search_python_package",
    "solve_module_error",
]
