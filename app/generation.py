"""Local LLM generation and query routing via Ollama."""

import json
import time
from collections.abc import Iterator
from functools import lru_cache
from typing import Any, Literal

import requests

from .core.config import get_settings
from .core.exceptions import GenerationError
from .core.observability import get_logger

logger = get_logger("rag.generation")

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:latest"


@lru_cache(maxsize=1)
def _get_session() -> requests.Session:
    return requests.Session()


def _post_ollama(payload: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    url = settings.ollama_generate_url
    session = _get_session()
    last_exc: Exception | None = None

    for attempt in range(settings.llm_max_retries + 1):
        try:
            response = session.post(
                url,
                json=payload,
                timeout=settings.llm_timeout_seconds,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < settings.llm_max_retries:
                backoff = 0.5 * (2**attempt)
                logger.warning(
                    "Ollama request failed, retrying",
                    extra={"extra_data": {"attempt": attempt + 1, "backoff_s": backoff}},
                )
                time.sleep(backoff)

    raise GenerationError(
        f"Ollama request failed after {settings.llm_max_retries + 1} attempts: {last_exc}",
        details={"url": url, "model": payload.get("model")},
    ) from last_exc


def generate_answer(
    prompt: str,
    model_name: str | None = None,
    temperature: float | None = None,
) -> str:
    """Generate a completion from the configured local Ollama model."""
    settings = get_settings()
    data = _post_ollama(
        {
            "model": model_name or settings.llm_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature if temperature is not None else settings.llm_temperature,
            },
        }
    )
    return data.get("response", "").strip()


def generate_answer_stream(
    prompt: str,
    model_name: str | None = None,
    temperature: float | None = None,
) -> Iterator[str]:
    """Stream completion tokens from the configured local Ollama model."""
    settings = get_settings()
    session = _get_session()
    payload = {
        "model": model_name or settings.llm_model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature if temperature is not None else settings.llm_temperature,
        },
    }
    try:
        with session.post(
            settings.ollama_generate_url,
            json=payload,
            stream=True,
            timeout=settings.llm_timeout_seconds,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("response", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break
    except requests.RequestException as exc:
        raise GenerationError(
            f"Ollama streaming request failed: {exc}",
            details={"url": settings.ollama_generate_url, "model": payload["model"]},
        ) from exc


def classify_question(question: str, model_name: str | None = None) -> Literal["DOCUMENT", "CHAT"]:
    """Use the local Ollama model to route a question to DOCUMENT or CHAT."""
    settings = get_settings()

    prompt = f"""You are a query router for a local RAG system.

Determine whether the user's question requires information
from the user's indexed documents.

Return exactly one word:

DOCUMENT
or
CHAT

Use DOCUMENT when the question asks about information,
facts, explanations, concepts, procedures, or content that
could reasonably require knowledge from the user's documents.

Use CHAT for normal conversation, greetings, small talk,
thanks, opinions, or questions that do not require the
user's documents.

Examples:

User: Hello
CHAT

User: How are you?
CHAT

User: Thanks
CHAT

User: What does RAG stand for?
DOCUMENT

User: Explain the vector database used in the project.
DOCUMENT

User: What is the purpose of chunking?
DOCUMENT

Now classify this question:

User: {question}

Classification:"""

    data = _post_ollama(
        {
            "model": model_name or settings.llm_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
    )

    classification = data.get("response", "").strip().upper()
    if "CHAT" in classification and "DOCUMENT" not in classification:
        return "CHAT"
    return "DOCUMENT"
