"""AI Writing Assistant logic for rewriting, grammar fixes, emails, and tone shifts."""

from __future__ import annotations

from dataclasses import dataclass

import config
from modules.ollama_client import OllamaClient


@dataclass(frozen=True)
class WritingResult:
    """Structured output from the AI Writing Assistant."""

    success: bool
    output_text: str = ""
    mode: str = ""
    duration_seconds: float = 0.0
    error: str = ""


def _build_writing_prompt(
    mode: str,
    text: str,
    tone: str,
    email_recipient: str,
    email_purpose: str,
    email_context: str,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for the selected writing mode."""
    system_prompt = (
        "You are an expert editor and business communication coach. "
        "Produce polished, natural, ready-to-use writing without unnecessary preamble."
    )

    if mode == "Rewrite Professionally":
        user_prompt = (
            "Rewrite the following text so it sounds clear, polished, and professional "
            "while preserving the original meaning. Return only the improved text.\n\n"
            f"Text:\n\"\"\"\n{text}\n\"\"\""
        )
        return system_prompt, user_prompt

    if mode == "Correct Grammar":
        user_prompt = (
            "Correct all grammar, spelling, punctuation, and awkward phrasing in the text below. "
            "Keep the author's voice intact. First provide the **Corrected Text**, then add a short "
            "bulleted list titled **Key Fixes** explaining the main corrections.\n\n"
            f"Text:\n\"\"\"\n{text}\n\"\"\""
        )
        return system_prompt, user_prompt

    if mode == "Generate Professional Email":
        recipient = email_recipient.strip() or "Recipient"
        purpose = email_purpose.strip()
        context = email_context.strip() or text.strip()
        user_prompt = (
            "Write a complete, professional email with a clear Subject line, greeting, concise body, "
            "and polite sign-off.\n\n"
            f"- Tone: {tone}\n"
            f"- Recipient: {recipient}\n"
            f"- Purpose: {purpose}\n"
            f"- Key details / draft notes: {context or 'None provided'}"
        )
        return system_prompt, user_prompt

    # Default / "Change Writing Tone"
    user_prompt = (
        f"Rewrite the following text in a **{tone}** tone while keeping the core message accurate. "
        "Return only the rewritten version.\n\n"
        f"Text:\n\"\"\"\n{text}\n\"\"\""
    )
    return system_prompt, user_prompt


def assist_writing(
    client: OllamaClient,
    model: str,
    mode: str,
    text: str = "",
    tone: str = "Professional",
    email_recipient: str = "",
    email_purpose: str = "",
    email_context: str = "",
) -> WritingResult:
    """Execute one of the writing assistant workflows via the local SLM."""
    if mode not in config.WRITING_MODES:
        return WritingResult(
            success=False,
            mode=mode,
            error=f"Unsupported writing mode: {mode}",
        )

    cleaned_text = text.strip()
    if mode == "Generate Professional Email":
        if not email_purpose.strip() and not cleaned_text and not email_context.strip():
            return WritingResult(
                success=False,
                mode=mode,
                error="Please describe the email purpose or key points before generating.",
            )
    elif not cleaned_text:
        return WritingResult(
            success=False,
            mode=mode,
            error="Please enter some text for the writing assistant to process.",
        )

    system_prompt, user_prompt = _build_writing_prompt(
        mode=mode,
        text=cleaned_text,
        tone=tone,
        email_recipient=email_recipient,
        email_purpose=email_purpose,
        email_context=email_context,
    )

    response = client.generate_text(
        model=model,
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.5,
    )

    if not response.success:
        return WritingResult(
            success=False,
            mode=mode,
            duration_seconds=response.duration_seconds,
            error=response.error,
        )

    return WritingResult(
        success=True,
        output_text=response.content,
        mode=mode,
        duration_seconds=response.duration_seconds,
    )
