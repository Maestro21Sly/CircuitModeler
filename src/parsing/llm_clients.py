"""Pluggable LLM client interfaces for the parsing baseline."""

from __future__ import annotations

import abc
import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping


class BaseLLMClient(abc.ABC):
    """Abstract client that returns raw text from an LLM provider."""

    @abc.abstractmethod
    def generate(self, prompt: str, *, metadata: Mapping[str, Any] | None = None) -> str:
        """Generate a raw string response for a prompt."""


class UnimplementedLLMClient(BaseLLMClient):
    """Placeholder client to adapt later for a real provider."""

    def generate(self, prompt: str, *, metadata: Mapping[str, Any] | None = None) -> str:
        raise NotImplementedError(
            "No live LLM provider is configured. Subclass BaseLLMClient and implement "
            "generate(), or use --parser-type rule_based / mock_llm."
        )


class MockLLMClient(BaseLLMClient):
    """Deterministic mock client for offline testing and dry runs."""

    def __init__(self, responder: Callable[[str, Mapping[str, Any] | None], dict[str, Any] | str]) -> None:
        self._responder = responder

    def generate(self, prompt: str, *, metadata: Mapping[str, Any] | None = None) -> str:
        response = self._responder(prompt, metadata)
        if isinstance(response, str):
            return response
        return json.dumps(response, ensure_ascii=True)


@dataclass(frozen=True)
class HuggingFaceGenerationConfig:
    """Runtime configuration for local Hugging Face text generation."""

    model_name_or_path: str
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False
    device_map: str = "auto"
    torch_dtype: str = "auto"
    trust_remote_code: bool = False
    local_files_only: bool = False


class HuggingFaceTextGenerationClient(BaseLLMClient):
    """Generate structured parser outputs with a local Hugging Face causal LM."""

    def __init__(self, config: HuggingFaceGenerationConfig) -> None:
        self.config = config
        self._generator = None

    def generate(self, prompt: str, *, metadata: Mapping[str, Any] | None = None) -> str:
        generator = self._get_generator()
        outputs = generator(
            prompt,
            max_new_tokens=self.config.max_new_tokens,
            do_sample=self.config.do_sample,
            temperature=None if not self.config.do_sample else self.config.temperature,
            top_p=None if not self.config.do_sample else self.config.top_p,
            return_full_text=False,
            pad_token_id=generator.tokenizer.eos_token_id,
        )
        if not outputs:
            raise RuntimeError("Hugging Face generation returned no outputs.")
        generated = outputs[0].get("generated_text", "")
        if not isinstance(generated, str) or not generated.strip():
            raise RuntimeError("Hugging Face generation returned an empty response.")
        return generated

    def _get_generator(self):
        if self._generator is not None:
            return self._generator

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face inference dependencies are missing. Install torch and transformers "
                "in the cluster environment before using --llm-provider huggingface."
            ) from exc

        torch_dtype = self._resolve_torch_dtype(torch, self.config.torch_dtype)
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name_or_path,
            trust_remote_code=self.config.trust_remote_code,
            local_files_only=self.config.local_files_only,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=self.config.device_map,
            trust_remote_code=self.config.trust_remote_code,
            local_files_only=self.config.local_files_only,
        )

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        self._generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
        )
        return self._generator

    @staticmethod
    def _resolve_torch_dtype(torch_module: Any, value: str):
        normalized = value.strip().lower()
        if normalized == "auto":
            return "auto"

        dtype_map = {
            "float32": torch_module.float32,
            "fp32": torch_module.float32,
            "float16": torch_module.float16,
            "fp16": torch_module.float16,
            "bfloat16": torch_module.bfloat16,
            "bf16": torch_module.bfloat16,
        }
        if normalized not in dtype_map:
            raise ValueError(
                f"Unsupported torch dtype '{value}'. Use one of: auto, float32, float16, bfloat16."
            )
        return dtype_map[normalized]


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    """Runtime configuration for a remote OpenAI-compatible chat endpoint.

    This backend is provider-agnostic: point ``base_url`` at any server that
    speaks the OpenAI ``/chat/completions`` format -- a self-hosted vLLM/TGI/
    Ollama server, an NVIDIA-hosted NIM endpoint, an internal model gateway, or
    the public OpenAI API. The API key is read from the environment variable
    named by ``api_key_env`` so no secret is hard-coded or logged.
    """

    base_url: str
    model: str
    api_key_env: str | None = "CM_LLM_API_KEY"
    api_key: str | None = None
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    timeout: float = 60.0


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Generate parser outputs through a remote OpenAI-compatible chat endpoint."""

    def __init__(self, config: OpenAICompatibleConfig) -> None:
        from src.utils.openai_compat import resolve_api_key

        if not config.base_url:
            raise ValueError(
                "OpenAICompatibleConfig requires a base_url (e.g. http://host:8000/v1)."
            )
        if not config.model:
            raise ValueError("OpenAICompatibleConfig requires a model name.")
        self.config = config
        self._api_key = resolve_api_key(config.api_key_env, config.api_key)

    def generate(self, prompt: str, *, metadata: Mapping[str, Any] | None = None) -> str:
        from src.utils.openai_compat import chat_completion

        return chat_completion(
            base_url=self.config.base_url,
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            api_key=self._api_key,
            timeout=self.config.timeout,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
        )
