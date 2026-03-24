"""FastAPI Server - Answer questions about your analysis using LLM."""

import os
import json
from typing import Optional
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from llm import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

app = FastAPI(title="CSV AI Analyst API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = "outputs"


class Question(BaseModel):
    question: str
    csv_path: Optional[str] = None


def load_json_file(filepath: str) -> dict:
    """Load JSON file safely."""
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            try:
                return json.load(f)
            except:
                return {}
    return {}


def load_all_analysis_data() -> dict:
    """Load all analysis output files."""
    data = {}

    files = {
        "profile": "profile.json",
        "eda": "eda_findings.json",
        "statistics": "statistics.json",
        "hypothesis": "hypothesis_results.json",
        "cleaner": "cleaner_summary.json",
        "pipeline_manifest": "pipeline_manifest.csv",
    }

    for key, filename in files.items():
        filepath = os.path.join(DATA_DIR, filename)
        if filename.endswith(".csv") and os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                data[key] = f.read()
        else:
            data[key] = load_json_file(filepath)

    # Load report.md
    report_path = os.path.join(DATA_DIR, "report.md")
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            data["report"] = f.read()
    else:
        data["report"] = "No analysis report found. Run analysis first."

    return data


@app.get("/")
def root():
    return {"message": "CSV AI Analyst API", "status": "running"}


@app.get("/status")
def status():
    """Check if analysis data is available."""
    data = load_all_analysis_data()
    has_data = any(data.values())
    return {
        "status": "ready" if has_data else "no_data",
        "available_files": {k: bool(v) for k, v in data.items()},
    }


@app.get("/data")
def get_all_data():
    """Get all analysis data."""
    return load_all_analysis_data()


@app.post("/ask")
def ask_question(q: Question):
    """Ask a question about the analyzed data."""
    # Load all analysis data
    data = load_all_analysis_data()

    if not any(data.values()):
        raise HTTPException(
            status_code=400, detail="No analysis data found. Run analysis first."
        )

    # Prepare context for LLM
    context_parts = []

    if data.get("profile"):
        context_parts.append(f"Data Profile: {json.dumps(data['profile'], indent=2)}")

    if data.get("eda"):
        context_parts.append(f"EDA Findings: {json.dumps(data['eda'], indent=2)}")

    if data.get("hypothesis"):
        context_parts.append(
            f"Statistical Tests: {json.dumps(data['hypothesis'], indent=2)}"
        )

    if data.get("pipeline_manifest"):
        context_parts.append(f"Pipeline manifest (CSV paths): {data['pipeline_manifest']!s}")

    context = "\n\n".join(context_parts)

    # Get LLM
    try:
        llm = get_llm()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM not available: {str(e)}")

    # Build prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a data analyst assistant. Use the provided analysis context to answer the user's question.
If the answer is not in the context, say so honestly.
Be concise but informative. Include specific numbers and findings when available.
The user's original task was: {user_task}""",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )

    # Get user task from profile if available
    user_task = data.get("profile", {}).get("user_task", "General data analysis")

    chain = prompt | llm | StrOutputParser()

    try:
        answer = chain.invoke(
            {"context": context, "question": q.question, "user_task": user_task}
        )
        return {"question": q.question, "answer": answer, "user_task": user_task}
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error generating answer: {str(e)}"
        )


@app.post("/analyze")
def trigger_analysis(csv_path: str, task: str = "Perform full data analysis"):
    """Trigger a new analysis (placeholder - runs main.py)."""
    # This would need to be implemented to actually run main.py
    return {
        "message": "Analysis triggered. Use: uv run main.py <csv_path> --task '<task>'",
        "csv_path": csv_path,
        "task": task,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
