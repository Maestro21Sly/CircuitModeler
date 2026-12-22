"""Vendor-neutral client for OpenAI-compatible chat-completion endpoints.

This module lets the parsing and VLM stages call any service that speaks the
OpenAI ``/chat/completions`` wire format -- a self-hosted vLLM/TGI/Ollama
server, an NVIDIA-hosted NIM endpoint, an internal model gateway, or the public
OpenAI API. Nothing here is tied to a specific provider: the base URL, model
name, and API key all come from the caller (and, by convention, from
environment variables). Only the Python standard library is used so the project
keeps a small, portable dependency footprint.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence


class OpenAICompatibleError(RuntimeError):
    """Raised when an OpenAI-compatible request fails or returns no usable text."""


def resolve_api_key(api_key_env: str | None, api_key: str | None = None) -> str | None:
    """Return an API key from an explicit value or an environment variable name.

    The environment variable is the preferred path so secrets never live in code,
    command lines, or run manifests. Returns ``None`` when neither is set, which is
    valid for endpoints that do not require authentication (e.g. a local vLLM box).
    """

    if api_key:
        return api_key
    if api_key_env:
        value = os.environ.get(api_key_env)
        if value:
            return value.strip()
    return None


def _completions_url(base_url: str) -> str:
    """Normalize a base URL into a full chat-completions URL.

    Accepts ``https://host/v1``, ``https://host/v1/``, or a URL that already ends
    in ``/chat/completions`` and returns a usable endpoint in every case.
    """

    trimmed = base_url.strip().rstrip("/")
    if not trimmed:
        raise OpenAICompatibleError("An OpenAI-compatible base URL is required but was empty.")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return f"{trimmed}/chat/completions"


def chat_completion(
    *,
    base_url: str,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    api_key: str | None = None,
    timeout: float = 60.0,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    extra_headers: Mapping[str, str] | None = None,
    extra_payload: Mapping[str, Any] | None = None,
) -> str:
    """Call an OpenAI-compatible chat endpoint and return the message text.

    Parameters mirror the common subset of the OpenAI chat API that every
    compatible server supports. ``messages`` is passed through verbatim, so the
    caller controls plain-text vs. multimodal (image) content.
    """

    if not model:
        raise OpenAICompatibleError("A model name is required for an OpenAI-compatible request.")

    url = _completions_url(base_url)
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if extra_payload:
        payload.update(extra_payload)

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:  # pragma: no cover - network error path
        detail = ""
        try:
            detail = exc.read().decode("utf-8")[:500]
        except Exception:
            detail = ""
        raise OpenAICompatibleError(
            f"OpenAI-compatible endpoint returned HTTP {exc.code} for model '{model}' at {url}. {detail}"
        ) from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network error path
        raise OpenAICompatibleError(
            f"Could not reach OpenAI-compatible endpoint at {url}: {exc.reason}. "
            "Check the base URL, VPN/network access, and that the server is running."
        ) from exc

    return _extract_message_text(body, url=url, model=model)


def _extract_message_text(body: str, *, url: str, model: str) -> str:
    """Pull ``choices[0].message.content`` out of a chat-completions response."""

    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise OpenAICompatibleError(
            f"OpenAI-compatible endpoint at {url} returned non-JSON output: {body[:200]}"
        ) from exc

    choices = data.get("choices")
    if not choices:
        raise OpenAICompatibleError(
            f"OpenAI-compatible response for model '{model}' had no choices: {body[:200]}"
        )

    message = choices[0].get("message") or {}
    content = message.get("content")

    # Most servers return a plain string; some multimodal servers return a list
    # of typed content parts. Handle both so the caller always gets text.
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") in (None, "text")
        ]
        content = "".join(parts)

    if not isinstance(content, str) or not content.strip():
        raise OpenAICompatibleError(
            f"OpenAI-compatible response for model '{model}' contained no text content."
        )
    return content
