"""Local Ollama REST API client with error handling and timeout protection.

Communicates strictly with the local Ollama server (no paid cloud AI APIs)
and converts network/HTTP errors into clear, beginner-friendly messages.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import requests

import config


@dataclass(frozen=True)
class ModelInfo:
    """Represents a locally installed Ollama model."""

    name: str
    size_bytes: int = 0
    size_human: str = "Unknown"
    parameter_size: str = ""
    quantization: str = ""
    modified_at: str = ""


@dataclass(frozen=True)
class OllamaStatus:
    """Connection status and installed model inventory from Ollama."""

    running: bool
    base_url: str
    models: list[ModelInfo] = field(default_factory=list)
    error: str = ""


@dataclass(frozen=True)
class OllamaResponse:
    """Structured result from an Ollama generation or chat request."""

    success: bool
    content: str = ""
    model: str = ""
    error: str = ""
    duration_seconds: float = 0.0
    eval_count: int = 0


def format_bytes(num_bytes: int) -> str:
    """Convert raw byte counts into human-readable MB or GB strings."""
    if num_bytes <= 0:
        return "Unknown"
    gb = num_bytes / (1024 ** 3)
    if gb >= 1.0:
        return f"{gb:.1f} GB"
    mb = num_bytes / (1024 ** 2)
    return f"{mb:.0f} MB"


def normalize_model_name(name: str) -> str:
    """Normalize an Ollama model name so implicit ':latest' tags match cleanly."""
    cleaned = name.strip()
    if not cleaned:
        return ""
    return cleaned if ":" in cleaned else f"{cleaned}:latest"


def is_model_installed(model_name: str, installed_models: list[ModelInfo]) -> bool:
    """Return True if the requested model exists among locally installed models."""
    target = normalize_model_name(model_name)
    if not target:
        return False
    installed_names = {normalize_model_name(m.name) for m in installed_models}
    return target in installed_names


class OllamaClient:
    """Thin, resilient HTTP client for Ollama's local REST API."""

    def __init__(
        self,
        base_url: str = config.DEFAULT_OLLAMA_BASE_URL,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()

    def check_connection(self) -> OllamaStatus:
        """Check whether the local Ollama server is reachable and list installed models."""
        url = f"{self.base_url}/api/tags"
        try:
            response = self.session.get(url, timeout=config.HEALTH_CHECK_TIMEOUT_SECONDS)
            response.raise_for_status()
            payload = response.json()
        except requests.ConnectionError:
            return OllamaStatus(
                running=False,
                base_url=self.base_url,
                error=(
                    "Cannot connect to Ollama on localhost. "
                    "Make sure Ollama is installed and running (`ollama serve`)."
                ),
            )
        except requests.Timeout:
            return OllamaStatus(
                running=False,
                base_url=self.base_url,
                error="Timed out while checking the local Ollama server.",
            )
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            return OllamaStatus(
                running=False,
                base_url=self.base_url,
                error=f"Ollama returned an unexpected HTTP error (status {status_code}).",
            )
        except (ValueError, requests.RequestException):
            return OllamaStatus(
                running=False,
                base_url=self.base_url,
                error="Received an invalid response from the local Ollama server.",
            )

        models = self._parse_models(payload)
        return OllamaStatus(running=True, base_url=self.base_url, models=models)

    def list_models(self) -> tuple[list[ModelInfo], str]:
        """Return installed models and an error message (empty string on success)."""
        status = self.check_connection()
        return status.models, status.error

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: float = config.GENERATION_TIMEOUT_SECONDS,
    ) -> OllamaResponse:
        """Send a chat completion request to `/api/chat` and return a structured response."""
        selected_model = model.strip()
        if not selected_model:
            return OllamaResponse(success=False, error="No model selected. Please choose a model first.")
        if not messages:
            return OllamaResponse(success=False, error="Cannot send an empty message list.")

        url = f"{self.base_url}/api/chat"
        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None and max_tokens > 0:
            options["num_predict"] = max_tokens

        body: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "stream": False,
            "options": options,
        }

        start = time.monotonic()
        try:
            response = self.session.post(url, json=body, timeout=timeout)
        except requests.ConnectionError:
            return OllamaResponse(
                success=False,
                model=selected_model,
                error=(
                    "Could not connect to Ollama. Please start Ollama (`ollama serve` or open "
                    "the Ollama app) and try again."
                ),
            )
        except requests.Timeout:
            return OllamaResponse(
                success=False,
                model=selected_model,
                error=(
                    f"The request timed out after {int(timeout)} seconds. "
                    "Try a shorter prompt or a smaller model like `llama3.2:1b`."
                ),
            )
        except requests.RequestException:
            return OllamaResponse(
                success=False,
                model=selected_model,
                error="A network error occurred while communicating with the local Ollama server.",
            )

        elapsed = round(time.monotonic() - start, 2)

        if response.status_code == 404:
            return OllamaResponse(
                success=False,
                model=selected_model,
                duration_seconds=elapsed,
                error=(
                    f"Model `{selected_model}` is not installed locally. "
                    f"Download it in your terminal with: `ollama pull {selected_model}`"
                ),
            )

        try:
            response.raise_for_status()
            data = response.json()
        except requests.HTTPError:
            detail = self._extract_error_detail(response)
            return OllamaResponse(
                success=False,
                model=selected_model,
                duration_seconds=elapsed,
                error=f"Ollama error ({response.status_code}): {detail}",
            )
        except ValueError:
            return OllamaResponse(
                success=False,
                model=selected_model,
                duration_seconds=elapsed,
                error="Ollama returned invalid JSON data.",
            )

        message_obj = data.get("message") or {}
        content = (message_obj.get("content") or "").strip()
        if not content:
            return OllamaResponse(
                success=False,
                model=selected_model,
                duration_seconds=elapsed,
                error="The model returned an empty response. Please try rephrasing your request.",
            )

        return OllamaResponse(
            success=True,
            content=content,
            model=data.get("model", selected_model),
            duration_seconds=elapsed,
            eval_count=int(data.get("eval_count") or 0),
        )

    def generate_text(
        self,
        model: str,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.4,
        max_tokens: int | None = None,
    ) -> OllamaResponse:
        """Run a single-turn instruction prompt using Ollama's chat template."""
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})
        return self.chat(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    @staticmethod
    def _parse_models(payload: dict[str, Any]) -> list[ModelInfo]:
        raw_models = payload.get("models") or []
        parsed: list[ModelInfo] = []
        for item in raw_models:
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            size_bytes = int(item.get("size") or 0)
            details = item.get("details") or {}
            parsed.append(
                ModelInfo(
                    name=name,
                    size_bytes=size_bytes,
                    size_human=format_bytes(size_bytes),
                    parameter_size=str(details.get("parameter_size") or ""),
                    quantization=str(details.get("quantization_level") or ""),
                    modified_at=str(item.get("modified_at") or ""),
                )
            )
        return sorted(parsed, key=lambda m: m.name.lower())

    @staticmethod
    def _extract_error_detail(response: requests.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("error"):
                return str(payload["error"])
        except ValueError:
            pass
        return "Unexpected server error."
