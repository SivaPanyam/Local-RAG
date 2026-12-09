"""Local Vision-Language Model (VLM) captioning and multimodal QA via Ollama."""

import base64
from pathlib import Path

import requests

from .core.config import get_settings
from .core.exceptions import GenerationError
from .core.observability import get_logger

logger = get_logger("rag.vision")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def encode_image_base64(image_path: str | Path) -> str:
    """Read an image file and return its base64-encoded string."""
    return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def describe_image(
    image_path: str | Path,
    *,
    prompt: str | None = None,
    model_name: str | None = None,
) -> str:
    """Generate a structured text + OCR description of an image using the local VLM."""
    settings = get_settings()
    model = model_name or settings.vision_model
    instruction = prompt or (
        "Describe this image in detail for search indexing. "
        "Transcribe all visible text, labels, table values, and diagram relationships accurately."
    )
    b64 = encode_image_base64(image_path)

    try:
        resp = requests.post(
            settings.ollama_generate_url,
            json={
                "model": model,
                "prompt": instruction,
                "images": [b64],
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=settings.llm_timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.RequestException as exc:
        raise GenerationError(
            f"Vision model description failed: {exc}",
            details={"model": model, "image_path": str(image_path)},
        ) from exc


def generate_multimodal_answer(
    prompt: str,
    image_paths: list[str | Path],
    *,
    model_name: str | None = None,
    temperature: float | None = None,
) -> str:
    """Generate a grounded answer using both text context and retrieved images."""
    settings = get_settings()
    model = model_name or settings.vision_model
    images_b64 = [encode_image_base64(p) for p in image_paths if Path(p).is_file()]

    try:
        resp = requests.post(
            settings.ollama_generate_url,
            json={
                "model": model,
                "prompt": prompt,
                "images": images_b64,
                "stream": False,
                "options": {
                    "temperature": temperature if temperature is not None else settings.llm_temperature,
                },
            },
            timeout=settings.llm_timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.RequestException as exc:
        raise GenerationError(
            f"Multimodal generation failed: {exc}",
            details={"model": model, "image_count": len(images_b64)},
        ) from exc
