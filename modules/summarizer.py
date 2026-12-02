"""Text summarization logic for short, medium, and detailed outputs."""

from __future__ import annotations

from dataclasses import dataclass

import config
from modules.ollama_client import OllamaClient


@dataclass(frozen=True)
class SummaryResult:
    """Structured output returned by the text summarizer."""

    success: bool
    summary: str = ""
    length_mode: str = "Medium"
    original_words: int = 0
    summary_words: int = 0
    reduction_percent: int = 0
    duration_seconds: float = 0.0
    error: str = ""


def count_words(text: str) -> int:
    """Count whitespace-separated words in a string."""
    return len(text.split())


def summarize_text(
    client: OllamaClient,
    model: str,
    text: str,
    length_mode: str = "Medium",
) -> SummaryResult:
    """Summarize the given text using the selected length preset."""
    cleaned_text = text.strip()
    if not cleaned_text:
        return SummaryResult(
            success=False,
            length_mode=length_mode,
            error="Please paste or type some text to summarize.",
        )

    original_words = count_words(cleaned_text)
    if original_words < 8:
        return SummaryResult(
            success=False,
            length_mode=length_mode,
            original_words=original_words,
            error="Please enter at least a few sentences (8+ words) so there is enough content to summarize.",
        )

    preset = config.SUMMARY_LENGTHS.get(length_mode, config.SUMMARY_LENGTHS["Medium"])
    system_prompt = (
        "You are a precise summarization assistant. Preserve factual accuracy, "
        "avoid inventing details not present in the source text, and return only the summary "
        "without introductory filler like 'Here is a summary'."
    )
    user_prompt = (
        f"Task: {preset['instruction']}\n\n"
        "Source text:\n"
        f"\"\"\"\n{cleaned_text}\n\"\"\""
    )

    response = client.generate_text(
        model=model,
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.3,
    )

    if not response.success:
        return SummaryResult(
            success=False,
            length_mode=length_mode,
            original_words=original_words,
            duration_seconds=response.duration_seconds,
            error=response.error,
        )

    summary_words = count_words(response.content)
    reduction = max(0, round((1 - (summary_words / original_words)) * 100)) if original_words else 0

    return SummaryResult(
        success=True,
        summary=response.content,
        length_mode=length_mode,
        original_words=original_words,
        summary_words=summary_words,
        reduction_percent=reduction,
        duration_seconds=response.duration_seconds,
    )
