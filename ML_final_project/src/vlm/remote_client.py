"""Vendor-neutral vision client for OpenAI-compatible multimodal endpoints.

Lets the VLM figure stage run against any server that accepts OpenAI-style
``image_url`` chat messages (a hosted Qwen2.5-VL NIM, an internal multimodal
gateway, a self-hosted vLLM vision server, etc.) instead of loading a local
checkpoint. The image is inlined as a base64 ``data:`` URI so no file hosting is
needed. Only the standard library is used.
"""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OpenAICompatibleVisionConfig:
    """Configuration for a remote OpenAI-compatible vision endpoint."""

    base_url: str
    model: str
    api_key_env: str | None = "CM_LLM_API_KEY"
    api_key: str | None = None
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    timeout: float = 120.0


def _image_to_data_uri(image_path: str) -> str:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"VLM image not found: {image_path}")
    mime, _ = mimetypes.guess_type(path.name)
    mime = mime or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class OpenAICompatibleVisionClient:
    """Send an image + prompt to a remote OpenAI-compatible chat endpoint."""

    def __init__(self, config: OpenAICompatibleVisionConfig) -> None:
        from src.utils.openai_compat import resolve_api_key

        if not config.base_url:
            raise ValueError(
                "OpenAICompatibleVisionConfig requires a base_url (e.g. http://host:8000/v1)."
            )
        if not config.model:
            raise ValueError("OpenAICompatibleVisionConfig requires a model name.")
        self.config = config
        self._api_key = resolve_api_key(config.api_key_env, config.api_key)

    def generate(self, *, prompt: str, image_path: str) -> str:
        from src.utils.openai_compat import chat_completion

        data_uri = _image_to_data_uri(image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return chat_completion(
            base_url=self.config.base_url,
            model=self.config.model,
            messages=messages,
            api_key=self._api_key,
            timeout=self.config.timeout,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
        )
