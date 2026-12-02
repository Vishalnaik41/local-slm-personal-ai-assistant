"""Chatbot conversation logic and history management."""

from __future__ import annotations

import config
from modules.ollama_client import OllamaClient, OllamaResponse


def build_chat_messages(
    history: list[dict[str, str]],
    system_prompt: str = config.DEFAULT_CHAT_SYSTEM_PROMPT,
    max_messages: int = config.MAX_CHAT_HISTORY_MESSAGES,
) -> list[dict[str, str]]:
    """Combine system instructions with the most recent conversation turns."""
    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    recent_history = history[-max_messages:] if max_messages > 0 else history
    for turn in recent_history:
        role = turn.get("role", "").strip()
        content = turn.get("content", "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    return messages


def send_chat_message(
    client: OllamaClient,
    model: str,
    history: list[dict[str, str]],
    user_message: str,
    system_prompt: str = config.DEFAULT_CHAT_SYSTEM_PROMPT,
    temperature: float = 0.7,
) -> tuple[list[dict[str, str]], OllamaResponse]:
    """Send a new user chat message and return updated history plus the model response.

    History is only updated with the new turn when the model responds successfully,
    preventing broken half-turns if Ollama is offline.
    """
    cleaned_input = user_message.strip()
    if not cleaned_input:
        return list(history), OllamaResponse(
            success=False,
            model=model,
            error="Please enter a message before sending.",
        )

    pending_history = [*history, {"role": "user", "content": cleaned_input}]
    messages = build_chat_messages(pending_history, system_prompt=system_prompt)
    result = client.chat(model=model, messages=messages, temperature=temperature)

    if not result.success:
        return list(history), result

    updated_history = [
        *pending_history,
        {
            "role": "assistant",
            "content": result.content,
            "model": result.model,
            "duration": str(result.duration_seconds),
        },
    ]
    return updated_history, result
