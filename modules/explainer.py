"""Concept Explainer logic supporting Beginner, Intermediate, and Advanced modes."""

from __future__ import annotations

from dataclasses import dataclass

import config
from modules.ollama_client import OllamaClient


@dataclass(frozen=True)
class ExplanationResult:
    """Structured explanation returned by the Concept Explainer."""

    success: bool
    explanation: str = ""
    topic: str = ""
    level: str = "Beginner"
    duration_seconds: float = 0.0
    error: str = ""


def explain_concept(
    client: OllamaClient,
    model: str,
    topic: str,
    level: str = "Beginner",
    include_examples: bool = True,
    focus_context: str = "",
) -> ExplanationResult:
    """Explain a complex topic in clear English tailored to the chosen difficulty level."""
    cleaned_topic = topic.strip()
    if not cleaned_topic:
        return ExplanationResult(
            success=False,
            topic=cleaned_topic,
            level=level,
            error="Please enter a topic or question you would like explained.",
        )

    preset = config.EXPLAINER_LEVELS.get(level, config.EXPLAINER_LEVELS["Beginner"])
    examples_clause = (
        "Include at least 2 concrete, relatable real-world examples or analogies."
        if include_examples
        else "Focus on a direct conceptual explanation."
    )
    context_clause = (
        f"\nAdditional user focus/context: {focus_context.strip()}"
        if focus_context.strip()
        else ""
    )

    system_prompt = (
        "You are a patient, gifted teacher who turns complicated ideas into crystal-clear English. "
        "Structure your response with clear headings and short, readable paragraphs."
    )
    user_prompt = (
        f"Topic to explain: {cleaned_topic}\n"
        f"Target audience level: {level}\n"
        f"Instruction: {preset['instruction']}\n"
        f"{examples_clause}"
        f"{context_clause}\n\n"
        "Format your answer with:\n"
        "1. **In Simple Words** (a short 2-3 sentence summary)\n"
        "2. **How It Works** (clear explanation matched to the selected level)\n"
        "3. **Examples & Analogies** (concrete examples)\n"
        "4. **Key Takeaway** (one memorable sentence)"
    )

    response = client.generate_text(
        model=model,
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.5,
    )

    if not response.success:
        return ExplanationResult(
            success=False,
            topic=cleaned_topic,
            level=level,
            duration_seconds=response.duration_seconds,
            error=response.error,
        )

    return ExplanationResult(
        success=True,
        explanation=response.content,
        topic=cleaned_topic,
        level=level,
        duration_seconds=response.duration_seconds,
    )
