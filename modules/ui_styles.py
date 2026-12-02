"""Theme palettes, custom CSS, and reusable HTML UI components for Streamlit."""

from __future__ import annotations

import html
from dataclasses import dataclass


@dataclass(frozen=True)
class ThemePalette:
    """Color tokens for Light and Dark application themes."""

    bg_app: str
    bg_sidebar: str
    bg_card: str
    bg_card_alt: str
    bg_input: str
    bg_user_bubble: str
    bg_assistant_bubble: str
    text_primary: str
    text_secondary: str
    text_on_accent: str
    border: str
    accent: str
    accent_hover: str
    accent_soft: str
    success_bg: str
    success_text: str
    warning_bg: str
    warning_text: str
    error_bg: str
    error_text: str


THEMES: dict[str, ThemePalette] = {
    "Dark": ThemePalette(
        bg_app="#0b1120",
        bg_sidebar="#111827",
        bg_card="#151f32",
        bg_card_alt="#1b2840",
        bg_input="#0f172a",
        bg_user_bubble="linear-gradient(135deg, #2563eb 0%, #4f46e5 100%)",
        bg_assistant_bubble="#172338",
        text_primary="#f1f5f9",
        text_secondary="#94a3b8",
        text_on_accent="#ffffff",
        border="#273652",
        accent="#3b82f6",
        accent_hover="#2563eb",
        accent_soft="rgba(59, 130, 246, 0.16)",
        success_bg="rgba(16, 185, 129, 0.16)",
        success_text="#34d399",
        warning_bg="rgba(245, 158, 11, 0.16)",
        warning_text="#fbbf24",
        error_bg="rgba(239, 68, 68, 0.16)",
        error_text="#f87171",
    ),
    "Light": ThemePalette(
        bg_app="#f4f7fb",
        bg_sidebar="#ffffff",
        bg_card="#ffffff",
        bg_card_alt="#eef2f8",
        bg_input="#ffffff",
        bg_user_bubble="linear-gradient(135deg, #2563eb 0%, #4f46e5 100%)",
        bg_assistant_bubble="#ffffff",
        text_primary="#0f172a",
        text_secondary="#475569",
        text_on_accent="#ffffff",
        border="#dbe3ef",
        accent="#2563eb",
        accent_hover="#1d4ed8",
        accent_soft="rgba(37, 99, 235, 0.10)",
        success_bg="rgba(16, 185, 129, 0.12)",
        success_text="#047857",
        warning_bg="rgba(245, 158, 11, 0.14)",
        warning_text="#b45309",
        error_bg="rgba(239, 68, 68, 0.12)",
        error_text="#b91c1c",
    ),
}


def build_theme_css(theme_name: str) -> str:
    """Return responsive CSS styling for the selected Light or Dark theme."""
    p = THEMES.get(theme_name, THEMES["Dark"])
    return f"""
    <style>
    :root {{
        --bg-app: {p.bg_app};
        --bg-sidebar: {p.bg_sidebar};
        --bg-card: {p.bg_card};
        --bg-card-alt: {p.bg_card_alt};
        --bg-input: {p.bg_input};
        --text-primary: {p.text_primary};
        --text-secondary: {p.text_secondary};
        --border-color: {p.border};
        --accent: {p.accent};
        --accent-soft: {p.accent_soft};
    }}

    .stApp {{
        background-color: {p.bg_app};
        color: {p.text_primary};
    }}

    header[data-testid="stHeader"] {{
        background-color: transparent;
    }}

    section[data-testid="stSidebar"] {{
        background-color: {p.bg_sidebar};
        border-right: 1px solid {p.border};
    }}

    section[data-testid="stSidebar"] * {{
        color: {p.text_primary};
    }}

    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
    label[data-testid="stWidgetLabel"] p, .stCaption, [data-testid="stCaptionContainer"] {{
        color: {p.text_primary};
    }}

    .stCaption, [data-testid="stCaptionContainer"] p {{
        color: {p.text_secondary} !important;
    }}

    /* Inputs, textareas, selectboxes */
    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] > div {{
        background-color: {p.bg_input} !important;
        color: {p.text_primary} !important;
        border: 1px solid {p.border} !important;
        border-radius: 10px !important;
    }}

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder {{
        color: {p.text_secondary} !important;
        opacity: 0.8;
    }}

    /* Buttons */
    .stButton > button {{
        border-radius: 10px;
        border: 1px solid {p.border};
        background-color: {p.bg_card};
        color: {p.text_primary};
        font-weight: 600;
        transition: all 0.18s ease;
    }}

    .stButton > button:hover {{
        border-color: {p.accent};
        color: {p.accent};
    }}

    .stButton > button[kind="primary"] {{
        background: {p.bg_user_bubble};
        color: {p.text_on_accent};
        border: none;
    }}

    .stButton > button[kind="primary"]:hover {{
        opacity: 0.92;
        color: {p.text_on_accent};
    }}

    /* Chat bubbles */
    [data-testid="stChatMessage"] {{
        background-color: {p.bg_assistant_bubble};
        border: 1px solid {p.border};
        border-radius: 16px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.06);
    }}

    [data-testid="stChatInput"] textarea {{
        background-color: {p.bg_input} !important;
        color: {p.text_primary} !important;
    }}

    /* Metrics & Expanders */
    [data-testid="stMetric"] {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }}

    [data-testid="stMetricValue"] {{
        color: {p.text_primary};
    }}

    [data-testid="stMetricLabel"] p {{
        color: {p.text_secondary} !important;
    }}

    [data-testid="stExpander"] {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 12px;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {p.bg_card};
        border-color: {p.border} !important;
        border-radius: 14px !important;
    }}

    /* Custom cards & badges */
    .slm-hero {{
        background: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 24px rgba(15, 23, 42, 0.08);
    }}

    .slm-hero-title {{
        font-size: 1.75rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        color: {p.text_primary};
        letter-spacing: -0.02em;
    }}

    .slm-hero-subtitle {{
        font-size: 0.98rem;
        color: {p.text_secondary};
        margin: 0 0 0.9rem 0;
    }}

    .slm-badge-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }}

    .slm-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: {p.accent_soft};
        color: {p.accent};
        border: 1px solid {p.border};
    }}

    .slm-badge-success {{
        background-color: {p.success_bg};
        color: {p.success_text};
        border-color: transparent;
    }}

    .slm-badge-error {{
        background-color: {p.error_bg};
        color: {p.error_text};
        border-color: transparent;
    }}

    .slm-badge-warning {{
        background-color: {p.warning_bg};
        color: {p.warning_text};
        border-color: transparent;
    }}

    .slm-card {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.75rem;
        height: 100%;
    }}

    .slm-card-title {{
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
        color: {p.text_primary};
    }}

    .slm-card-desc {{
        font-size: 0.9rem;
        color: {p.text_secondary};
        line-height: 1.45;
        margin: 0;
    }}

    .slm-user-bubble-wrap {{
        display: flex;
        justify-content: flex-end;
        margin: 0.45rem 0 0.75rem 0;
    }}

    .slm-user-bubble {{
        max-width: 82%;
        background: {p.bg_user_bubble};
        color: {p.text_on_accent};
        padding: 0.8rem 1.05rem;
        border-radius: 16px 16px 4px 16px;
        font-size: 0.95rem;
        line-height: 1.5;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.22);
        white-space: pre-wrap;
        word-wrap: break-word;
    }}

    .slm-meta-tag {{
        font-size: 0.75rem;
        color: {p.text_secondary};
        margin-top: 0.25rem;
    }}
    </style>
    """


def render_status_badge(is_running: bool, label_running: str = "Ollama Online", label_offline: str = "Ollama Offline") -> str:
    """Return an HTML status pill indicating Ollama server availability."""
    if is_running:
        return f'<span class="slm-badge slm-badge-success">● {html.escape(label_running)}</span>'
    return f'<span class="slm-badge slm-badge-error">● {html.escape(label_offline)}</span>'


def render_user_bubble(text: str) -> str:
    """Render an escaped, right-aligned user chat bubble."""
    safe_text = html.escape(text)
    return (
        '<div class="slm-user-bubble-wrap">'
        f'<div class="slm-user-bubble">{safe_text}</div>'
        "</div>"
    )


def render_feature_card(icon: str, title: str, description: str) -> str:
    """Render a dashboard feature overview card."""
    return (
        '<div class="slm-card">'
        f'<div class="slm-card-title">{html.escape(icon)} {html.escape(title)}</div>'
        f'<p class="slm-card-desc">{html.escape(description)}</p>'
        "</div>"
    )
