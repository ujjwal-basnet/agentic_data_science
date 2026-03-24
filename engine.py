"""Engine: Planner + Executor + ExecutionTrace."""

import json
import time
import logging
from typing import Optional, Any, Callable

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from mcp import create_mcp_message, log_mcp, resolve_dependencies

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExecutionTrace:
    def __init__(self, goal: str = ""):
        self.goal = goal
        self.plan = None
        self.steps = []
        self.status = "Initialized"
        self.final_output = None
        self.start_time = time.time()
        self.duration = None

    def log_plan(self, plan: list):
        self.plan = plan

    def log_step(
        self,
        step_num: int,
        agent: str,
        planned_input: dict,
        mcp_output: dict,
        resolved_input: dict,
    ):
        self.steps.append(
            {
                "step": step_num,
                "agent": agent,
                "planned_input": planned_input,
                "resolved_context": resolved_input,
                "output": mcp_output["content"],
            }
        )

    def finalize(self, status: str, final_output: Any = None):
        self.status = status
        self.final_output = final_output
        self.duration = time.time() - self.start_time

    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "plan": self.plan,
            "steps": self.steps,
            "status": self.status,
            "final_output": self.final_output,
            "duration": self.duration,
        }


def planner(goal: str, capabilities: str, llm) -> list:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are the Planner for a CSV analysis system.
Given a goal, output a JSON execution plan using the available agents.

AVAILABLE AGENTS:
"""
                + capabilities
                + """

OUTPUT FORMAT — must be exactly this structure:
{
  "plan": [
    {"step": 1, "agent": "Profiler",  "input": {"csv_path": "..."}},
    {"step": 2, "agent": "EDA",       "input": {"csv_path": "...", "profile": "$$STEP_1_OUTPUT$$"}}
  ]
}

Use $$STEP_X_OUTPUT$$ to reference output from step X.
Only output valid JSON — no text, no fences.""",
            ),
            ("human", "Goal: {goal}"),
        ]
    )

    chain = prompt | llm | JsonOutputParser()
    try:
        plan_data = chain.invoke({"goal": goal})
        if isinstance(plan_data, dict) and "plan" in plan_data:
            return plan_data["plan"]
        raise ValueError(f"Planner returned unexpected structure: {plan_data}")
    except Exception as e:
        logger.error(f"Planner error: {e}")
        raise


def executor_loop(plan: list, registry: Any, llm, max_retries: int = 3) -> tuple:
    trace = ExecutionTrace()
    state = {}

    for step in plan:
        step_num = step["step"]
        agent_name = step["agent"]
        raw_input = step["input"]

        handler = registry.get_handler(agent_name, llm=llm)
        resolved_input = resolve_dependencies(raw_input, state)
        mcp_input = create_mcp_message("Engine", resolved_input, {"step": step_num})

        for attempt in range(max_retries):
            logger.info(
                f"[Executor] Step {step_num} ({agent_name}) - Attempt {attempt + 1}/{max_retries}"
            )
            mcp_output = handler(mcp_input)
            log_mcp(mcp_output)

            content = mcp_output.get("content", {})
            if content.get("status") == "error":
                error_msg = content.get("error", "Unknown error")
                logger.warning(f"[Executor] Step {step_num} error: {error_msg}")
                mcp_input["content"]["retry_errors"] = [error_msg]
                continue

            if content.get("action") == "retry":
                errors = content.get("errors", [])
                logger.warning(
                    f"[Executor] Step {step_num} validation failed: {errors}"
                )
                mcp_input["content"]["retry_errors"] = errors
                continue

            break
        else:
            trace.finalize(f"Failed at Step {step_num} after {max_retries} retries")
            return None, trace

        state[f"STEP_{step_num}_OUTPUT"] = mcp_output["content"]
        trace.log_step(step_num, agent_name, raw_input, mcp_output, resolved_input)

    final = state.get(f"STEP_{len(plan)}_OUTPUT")
    trace.finalize("Success", final)
    return final, trace


def run_pipeline(goal: str, csv_path: str, llm, registry: Any) -> tuple:
    capabilities = registry.get_capabilities_description()
    plan = planner(goal, capabilities, llm)
    trace = ExecutionTrace(goal)
    trace.log_plan(plan)

    state = {}
    for step in plan:
        step_num = step["step"]
        agent_name = step["agent"]
        raw_input = step["input"]

        resolved_input = resolve_dependencies(raw_input, state)
        mcp_input = create_mcp_message(
            "Engine", resolved_input, {"step": step_num, "csv_path": csv_path}
        )

        handler = registry.get_handler(agent_name, llm=llm)
        mcp_output = handler(mcp_input)
        log_mcp(mcp_output)

        state[f"STEP_{step_num}_OUTPUT"] = mcp_output["content"]
        trace.log_step(step_num, agent_name, raw_input, mcp_output, resolved_input)

    final = state.get(f"STEP_{len(plan)}_OUTPUT")
    trace.finalize("Success", final)
    return final, trace
