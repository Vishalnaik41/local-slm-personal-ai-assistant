"""Application configuration for the Local SLM Personal AI Assistant.

All model endpoints, timeouts, default SLMs, and feature presets live here so
the rest of the application stays clean and easy to configure.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


APP_TITLE = "Local SLM Personal AI Assistant"
APP_SUBTITLE = "Private, offline-capable AI powered by Ollama Small Language Models"
APP_VERSION = "1.0.0"

# Local Ollama API settings (never connects to paid cloud APIs)
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.2:1b")

# Timeouts in seconds
HEALTH_CHECK_TIMEOUT_SECONDS = 3.0
MODEL_LIST_TIMEOUT_SECONDS = 5.0
GENERATION_TIMEOUT_SECONDS = 120.0

# Conversation memory limits
MAX_CHAT_HISTORY_MESSAGES = 40


@dataclass(frozen=True)
class ModelRecommendation:
    """Metadata describing a laptop-friendly Small Language Model."""

    name: str
    size_label: str
    ram_required: str
    description: str


RECOMMENDED_MODELS: tuple[ModelRecommendation, ...] = (
    ModelRecommendation(
        name="llama3.2:1b",
        size_label="~1.3 GB",
        ram_required="4 GB+ RAM",
        description="Default ultra-fast SLM. Ideal for 8 GB laptops, quick chat, summaries, and rewriting.",
    ),
    ModelRecommendation(
        name="llama3.2:3b",
        size_label="~2.0 GB",
        ram_required="8 GB+ RAM",
        description="Higher reasoning quality while staying compact on Apple Silicon and modern laptops.",
    ),
    ModelRecommendation(
        name="qwen2.5:1.5b",
        size_label="~1.0 GB",
        ram_required="4 GB+ RAM",
        description="Crisp instruction following and structured explanations in a tiny footprint.",
    ),
    ModelRecommendation(
        name="gemma2:2b",
        size_label="~1.6 GB",
        ram_required="6 GB+ RAM",
        description="Strong writing fluency and clear educational explanations.",
    ),
    ModelRecommendation(
        name="phi3:mini",
        size_label="~2.2 GB",
        ram_required="8 GB+ RAM",
        description="Compact reasoning-focused model good for technical concepts.",
    ),
)

# Feature presets
SUMMARY_LENGTHS: dict[str, dict[str, str]] = {
    "Short": {
        "label": "Short (2-3 sentences)",
        "instruction": "Write a concise summary in 2 to 3 clear sentences capturing only the core point.",
    },
    "Medium": {
        "label": "Medium (1 paragraph + key bullets)",
        "instruction": "Write a balanced summary consisting of one short overview paragraph followed by 3 to 5 bullet points of key takeaways.",
    },
    "Detailed": {
        "label": "Detailed (Structured breakdown)",
        "instruction": "Write a comprehensive, well-structured summary with: (1) Overview, (2) Main Points as bullet points, and (3) Key Conclusions or Action Items.",
    },
}

WRITING_MODES: tuple[str, ...] = (
    "Rewrite Professionally",
    "Correct Grammar",
    "Generate Professional Email",
    "Change Writing Tone",
)

WRITING_TONES: tuple[str, ...] = (
    "Professional",
    "Friendly & Warm",
    "Formal & Executive",
    "Concise & Direct",
    "Persuasive",
    "Empathetic",
)

EXPLAINER_LEVELS: dict[str, dict[str, str]] = {
    "Beginner": {
        "label": "Beginner (No jargon, everyday analogies)",
        "instruction": (
            "Explain as if speaking to a curious complete beginner. Avoid technical jargon "
            "or immediately define any simple term you introduce. Use everyday analogies."
        ),
    },
    "Intermediate": {
        "label": "Intermediate (Clear concepts + practical context)",
        "instruction": (
            "Explain for someone with basic familiarity. Connect core mechanics, explain why "
            "it matters in practice, and define specialized terms clearly."
        ),
    },
    "Advanced": {
        "label": "Advanced (Deep intuition, edge cases & trade-offs)",
        "instruction": (
            "Provide a rigorous, structured explanation covering underlying mechanisms, "
            "trade-offs, edge cases, and technical nuances while keeping prose lucid."
        ),
    },
}

DEFAULT_CHAT_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise personal AI assistant running locally on the "
    "user's laptop. Answer clearly, admit when you are unsure, and keep explanations easy to read."
)
