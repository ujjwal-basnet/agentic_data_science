"""LLM client setup using LangChain with OpenRouter."""

import os
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

load_dotenv()

llm_instance: Optional[ChatOpenAI] = None


def get_llm(
    model: str = "stepfun/step-3.5-flash:free",
    temperature: float = 0,
) -> ChatOpenAI:
    global llm_instance
    if llm_instance is None:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENROUTER_API_KEY not set. Create a .env file with your API key."
            )
        llm_instance = ChatOpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            model=model,
            temperature=temperature,
        )
    return llm_instance


def clean_code(text: str) -> str:
    text = text.strip()
    if text.startswith("```python"):
        text = text[9:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def get_str_parser() -> StrOutputParser:
    return StrOutputParser()


def get_json_parser() -> JsonOutputParser:
    return JsonOutputParser()
