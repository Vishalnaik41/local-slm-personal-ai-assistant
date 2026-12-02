"""Streamlit entry point for the Local SLM Personal AI Assistant."""

from __future__ import annotations

import html
import streamlit as st

import config
from modules.chatbot import send_chat_message
from modules.explainer import explain_concept
from modules.ollama_client import OllamaClient, OllamaStatus, is_model_installed
from modules.summarizer import summarize_text
from modules.ui_styles import (
    build_theme_css,
    render_feature_card,
    render_status_badge,
    render_user_bubble,
)
from modules.writing_assistant import assist_writing

PAGES = (
    "Dashboard",
    "AI Chatbot",
    "Text Summarizer",
    "AI Writing Assistant",
    "Concept Explainer",
    "Model Manager",
)

SAMPLE_ARTICLE = (
    "Small Language Models (SLMs) are compact AI models—typically ranging from 1 billion to "
    "7 billion parameters—designed to run directly on personal laptops and edge devices. "
    "Unlike massive cloud models that send your data to remote data centers and charge per token, "
    "SLMs process everything locally on your own CPU or GPU. This brings three practical advantages: "
    "complete data privacy, zero API costs, and the ability to work offline on a flight or train. "
    "Modern quantized models such as Llama 3.2 1B can run comfortably on laptops with 8 GB of RAM, "
    "making everyday tasks like drafting emails, summarizing meeting notes, and explaining new topics "
    "fast and accessible."
)

SAMPLE_ROUGH_NOTE = (
    "hi team i wanted to tell u that the report wont be ready today cuz some numbers from sales "
    "didnt come in yet. i think we can finish it by thursday afternoon if thats ok with everyone. "
    "let me know if u need anything else from my side."
)


def init_session_state() -> None:
    """Initialize persistent Streamlit session state keys cleanly."""
    defaults: dict[str, object] = {
        "active_page": "Dashboard",
        "theme": "Dark",
        "ollama_base_url": config.DEFAULT_OLLAMA_BASE_URL,
        "selected_model": config.DEFAULT_MODEL,
        "chat_history": [],
        "chat_system_prompt": config.DEFAULT_CHAT_SYSTEM_PROMPT,
        "chat_temperature": 0.7,
        "stats": {"chats": 0, "summaries": 0, "writings": 0, "explanations": 0},
        "summarizer_input": "",
        "last_summary": None,
        "writing_input": "",
        "last_writing": None,
        "explainer_topic": "",
        "last_explanation": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_client() -> OllamaClient:
    """Create an OllamaClient configured with the active local base URL."""
    return OllamaClient(base_url=st.session_state["ollama_base_url"])


def navigate_to(page_name: str) -> None:
    """Switch the active page and rerun."""
    st.session_state["active_page"] = page_name
    st.rerun()


def render_model_setup_help(status: OllamaStatus, selected_model: str) -> None:
    """Show beginner-friendly macOS setup instructions when Ollama or a model is missing."""
    if not status.running:
        st.error(status.error or "Local Ollama server is not reachable.")
        with st.expander("How to start Ollama on macOS (Step-by-step)", expanded=True):
            st.markdown(
                """
                1. **Install Ollama** (if you haven't yet):
                   - Download from [ollama.com/download](https://ollama.com/download), **or** run in Terminal:
                     ```bash
                     brew install ollama
                     ```
                2. **Start the local Ollama server**:
                   - Open the **Ollama** app from Applications, **or** run in Terminal:
                     ```bash
                     ollama serve
                     ```
                3. **Download the default model (`llama3.2:1b`, ~1.3 GB)**:
                   ```bash
                   ollama pull llama3.2:1b
                   ```
                4. Click **Refresh Connection** in the sidebar.
                """
            )
        return

    if not is_model_installed(selected_model, status.models):
        st.warning(
            f"Model `{selected_model}` is not installed locally yet. "
            f"Run `ollama pull {selected_model}` in Terminal, or pick an installed model in the sidebar."
        )


def render_sidebar(status: OllamaStatus) -> None:
    """Render sidebar navigation, theme switcher, status pill, and model selector."""
    with st.sidebar:
        st.markdown(f"### 🧠 {config.APP_TITLE}")
        st.caption("100% Local • Private • Free")

        # Status badge
        st.markdown(
            render_status_badge(status.running),
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("**Navigation**")
        for page in PAGES:
            is_current = st.session_state["active_page"] == page
            button_type = "primary" if is_current else "secondary"
            if st.button(page, key=f"nav_{page}", use_container_width=True, type=button_type):
                navigate_to(page)

        st.markdown("---")
        st.markdown("**Active Model**")
        installed_names = [m.name for m in status.models]
        if installed_names:
            current = st.session_state["selected_model"]
            if current not in installed_names:
                options = [current, *installed_names]
            else:
                options = installed_names
            chosen = st.selectbox(
                "Choose local SLM",
                options=options,
                index=options.index(current),
                label_visibility="collapsed",
            )
            st.session_state["selected_model"] = chosen
        else:
            manual_model = st.text_input(
                "Model name",
                value=st.session_state["selected_model"],
                help="Default is llama3.2:1b. Pull models with `ollama pull <model>`.",
            )
            st.session_state["selected_model"] = manual_model.strip() or config.DEFAULT_MODEL

        if st.button("🔄 Refresh Connection", use_container_width=True):
            st.rerun()

        st.markdown("---")
        theme_choice = st.radio(
            "Appearance",
            options=("Dark", "Light"),
            index=0 if st.session_state["theme"] == "Dark" else 1,
            horizontal=True,
        )
        if theme_choice != st.session_state["theme"]:
            st.session_state["theme"] = theme_choice
            st.rerun()


def render_dashboard(status: OllamaStatus) -> None:
    """Render the welcome dashboard with system status, quick launch cards, and tips."""
    selected_model = st.session_state["selected_model"]
    model_ready = status.running and is_model_installed(selected_model, status.models)

    model_badge_class = "slm-badge-success" if model_ready else "slm-badge-warning"
    model_state_text = "Ready" if model_ready else "Setup Needed"

    st.markdown(
        f"""
        <div class="slm-hero">
            <div class="slm-hero-title">Local SLM Personal AI Assistant</div>
            <p class="slm-hero-subtitle">{html.escape(config.APP_SUBTITLE)}</p>
            <div class="slm-badge-row">
                {render_status_badge(status.running)}
                <span class="slm-badge {model_badge_class}">🤖 Model: {html.escape(selected_model)} ({model_state_text})</span>
                <span class="slm-badge">🔒 Offline-Capable • No Paid APIs</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_model_setup_help(status, selected_model)

    # Session metrics
    stats = st.session_state["stats"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Installed Models", len(status.models))
    col2.metric("Chat Messages", stats["chats"])
    col3.metric("Summaries Created", stats["summaries"])
    col4.metric("Writing & Explainers", stats["writings"] + stats["explanations"])

    st.markdown("### Choose a Workspace Tool")

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.markdown(
            render_feature_card(
                "💬",
                "AI Chatbot",
                "Have private multi-turn conversations with full message history, custom instructions, and error-safe local inference.",
            ),
            unsafe_allow_html=True,
        )
        if st.button("Open AI Chatbot", key="dash_chat", use_container_width=True, type="primary"):
            navigate_to("AI Chatbot")

    with row1_col2:
        st.markdown(
            render_feature_card(
                "📝",
                "Text Summarizer",
                "Turn long articles, notes, or reports into Short, Medium, or Detailed summaries with word-count reduction stats.",
            ),
            unsafe_allow_html=True,
        )
        if st.button("Open Text Summarizer", key="dash_sum", use_container_width=True, type="primary"):
            navigate_to("Text Summarizer")

    st.write("")
    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.markdown(
            render_feature_card(
                "✍️",
                "AI Writing Assistant",
                "Rewrite drafts professionally, fix grammar errors, generate polished emails, or adapt your writing tone.",
            ),
            unsafe_allow_html=True,
        )
        if st.button("Open Writing Assistant", key="dash_write", use_container_width=True, type="primary"):
            navigate_to("AI Writing Assistant")

    with row2_col2:
        st.markdown(
            render_feature_card(
                "🎓",
                "Concept Explainer",
                "Understand complex topics in simple English across Beginner, Intermediate, and Advanced levels with real-world examples.",
            ),
            unsafe_allow_html=True,
        )
        if st.button("Open Concept Explainer", key="dash_explain", use_container_width=True, type="primary"):
            navigate_to("Concept Explainer")

    st.write("")
    with st.expander("💡 Why Small Language Models (SLMs) on Your Laptop?"):
        st.markdown(
            "- **100% Private:** Your chats, emails, and notes never leave your Mac.\n"
            "- **Zero Subscription Fees:** No API keys, no monthly bills, no rate limits.\n"
            "- **Fast on 8 GB Laptops:** Models like `llama3.2:1b` (~1.3 GB) run smoothly on Apple Silicon and modern laptops."
        )


def render_chatbot_page(status: OllamaStatus) -> None:
    """Render the interactive AI Chatbot page."""
    selected_model = st.session_state["selected_model"]
    st.markdown("## 💬 AI Chatbot")
    st.markdown(
        f'<div class="slm-badge-row">'
        f'{render_status_badge(status.running)}'
        f'<span class="slm-badge">🤖 Active Model: {html.escape(selected_model)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    render_model_setup_help(status, selected_model)

    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        with st.expander("⚙️ Assistant Settings"):
            st.session_state["chat_system_prompt"] = st.text_area(
                "System Prompt (Personality)",
                value=st.session_state["chat_system_prompt"],
                height=80,
            )
            st.session_state["chat_temperature"] = st.slider(
                "Creativity (Temperature)",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["chat_temperature"]),
                step=0.1,
                help="Lower = more focused and factual. Higher = more creative.",
            )
    with top_col2:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    history: list[dict[str, str]] = st.session_state["chat_history"]

    # Starter prompts when empty
    selected_starter: str | None = None
    if not history:
        st.info("Start a conversation below, or click a quick starter prompt:")
        s_col1, s_col2, s_col3 = st.columns(3)
        if s_col1.button("Explain what an SLM is", use_container_width=True):
            selected_starter = "Explain in 3 short sentences what a Small Language Model is and why it runs locally."
        if s_col2.button("3 productivity tips", use_container_width=True):
            selected_starter = "Give me 3 practical focus tips for studying or coding without distractions."
        if s_col3.button("Draft a meeting agenda", use_container_width=True):
            selected_starter = "Create a concise 30-minute project kickoff meeting agenda."

    # Display conversation bubbles
    for msg in history:
        if msg["role"] == "user":
            st.markdown(render_user_bubble(msg["content"]), unsafe_allow_html=True)
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(msg["content"])
                model_label = msg.get("model") or selected_model
                duration = msg.get("duration")
                meta = f"Model: {model_label}" + (f" • {duration}s" if duration else "")
                st.caption(meta)

    user_prompt = st.chat_input("Type your message and press Enter...")
    prompt_to_send = user_prompt or selected_starter

    if prompt_to_send:
        st.markdown(render_user_bubble(prompt_to_send), unsafe_allow_html=True)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner(f"Thinking locally with `{selected_model}`..."):
                client = get_client()
                updated_history, result = send_chat_message(
                    client=client,
                    model=selected_model,
                    history=history,
                    user_message=prompt_to_send,
                    system_prompt=st.session_state["chat_system_prompt"],
                    temperature=float(st.session_state["chat_temperature"]),
                )
        if result.success:
            st.session_state["chat_history"] = updated_history
            st.session_state["stats"]["chats"] += 1
            st.rerun()
        else:
            st.error(result.error)


def render_summarizer_page(status: OllamaStatus) -> None:
    """Render the Text Summarizer tool."""
    selected_model = st.session_state["selected_model"]
    st.markdown("## 📝 Text Summarizer")
    st.caption(f"Running locally on `{selected_model}` • Short, Medium, and Detailed modes")
    render_model_setup_help(status, selected_model)

    col_left, col_right = st.columns([2, 1])
    with col_left:
        uploaded = st.file_uploader("Optional: Upload a `.txt` or `.md` file", type=["txt", "md"])
        if uploaded is not None:
            try:
                st.session_state["summarizer_input"] = uploaded.read().decode("utf-8")
            except UnicodeDecodeError:
                st.error("Could not decode the uploaded file as UTF-8 text.")

    with col_right:
        st.write("")
        st.write("")
        if st.button("📄 Load Sample Text", use_container_width=True):
            st.session_state["summarizer_input"] = SAMPLE_ARTICLE
            st.rerun()

    text_input = st.text_area(
        "Paste the text you want to summarize",
        value=st.session_state["summarizer_input"],
        height=220,
        placeholder="Paste an article, meeting transcript, essay, or notes here...",
    )
    st.session_state["summarizer_input"] = text_input

    length_options = list(config.SUMMARY_LENGTHS.keys())
    selected_length = st.radio(
        "Summary Length",
        options=length_options,
        format_func=lambda k: config.SUMMARY_LENGTHS[k]["label"],
        horizontal=True,
        index=1,
    )

    if st.button("✨ Generate Summary", type="primary", use_container_width=True):
        with st.spinner(f"Summarizing ({selected_length}) using `{selected_model}`..."):
            result = summarize_text(
                client=get_client(),
                model=selected_model,
                text=text_input,
                length_mode=selected_length,
            )
        st.session_state["last_summary"] = result
        if result.success:
            st.session_state["stats"]["summaries"] += 1

    last_result = st.session_state.get("last_summary")
    if last_result is not None:
        if last_result.success:
            st.markdown("### Summary Output")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Original Words", last_result.original_words)
            m2.metric("Summary Words", last_result.summary_words)
            m3.metric("Compressed By", f"{last_result.reduction_percent}%")
            m4.metric("Time Taken", f"{last_result.duration_seconds}s")

            with st.container(border=True):
                st.markdown(last_result.summary)

            st.download_button(
                "⬇️ Download Summary (.md)",
                data=last_result.summary,
                file_name="summary.md",
                mime="text/markdown",
            )
        else:
            st.error(last_result.error)


def render_writing_page(status: OllamaStatus) -> None:
    """Render the AI Writing Assistant tool."""
    selected_model = st.session_state["selected_model"]
    st.markdown("## ✍️ AI Writing Assistant")
    st.caption(f"Running locally on `{selected_model}` • Polish drafts, grammar, emails, and tone")
    render_model_setup_help(status, selected_model)

    mode = st.selectbox("Select Writing Task", options=list(config.WRITING_MODES))

    tone = "Professional"
    email_recipient = ""
    email_purpose = ""
    email_context = ""
    text_input = ""

    if mode in {"Generate Professional Email", "Change Writing Tone"}:
        tone = st.selectbox("Target Tone", options=list(config.WRITING_TONES))

    if mode == "Generate Professional Email":
        c1, c2 = st.columns(2)
        with c1:
            email_recipient = st.text_input(
                "Recipient (e.g., Hiring Manager, Team, Client)",
                placeholder="Project Manager",
            )
        with c2:
            email_purpose = st.text_input(
                "Email Purpose",
                placeholder="Request a 2-day deadline extension due to updated data",
            )
        email_context = st.text_area(
            "Additional Details or Rough Notes (optional)",
            height=140,
            placeholder="Mention that the first draft is complete and we are waiting on final QA checks.",
        )
    else:
        col_a, col_b = st.columns([3, 1])
        with col_b:
            if st.button("📄 Load Sample Draft", use_container_width=True):
                st.session_state["writing_input"] = SAMPLE_ROUGH_NOTE
                st.rerun()
        text_input = st.text_area(
            "Enter your text",
            value=st.session_state["writing_input"],
            height=190,
            placeholder="Paste an email draft, paragraph, or message you want improved...",
        )
        st.session_state["writing_input"] = text_input

    if st.button("🪄 Improve Writing", type="primary", use_container_width=True):
        with st.spinner(f"Working on `{mode}` with `{selected_model}`..."):
            result = assist_writing(
                client=get_client(),
                model=selected_model,
                mode=mode,
                text=text_input,
                tone=tone,
                email_recipient=email_recipient,
                email_purpose=email_purpose,
                email_context=email_context,
            )
        st.session_state["last_writing"] = result
        if result.success:
            st.session_state["stats"]["writings"] += 1

    last_result = st.session_state.get("last_writing")
    if last_result is not None:
        if last_result.success:
            st.markdown(f"### Result ({last_result.mode})")
            st.caption(f"Completed in {last_result.duration_seconds}s using `{selected_model}`")
            with st.container(border=True):
                st.markdown(last_result.output_text)
            st.download_button(
                "⬇️ Download Output (.txt)",
                data=last_result.output_text,
                file_name="writing_output.txt",
                mime="text/plain",
            )
        else:
            st.error(last_result.error)


def render_explainer_page(status: OllamaStatus) -> None:
    """Render the Concept Explainer tool."""
    selected_model = st.session_state["selected_model"]
    st.markdown("## 🎓 Concept Explainer")
    st.caption(f"Running locally on `{selected_model}` • Clear explanations tailored to your level")
    render_model_setup_help(status, selected_model)

    st.markdown("**Try a quick topic:**")
    t1, t2, t3, t4 = st.columns(4)
    if t1.button("How APIs Work", use_container_width=True):
        st.session_state["explainer_topic"] = "How REST APIs work"
        st.rerun()
    if t2.button("Neural Networks", use_container_width=True):
        st.session_state["explainer_topic"] = "How Neural Networks learn"
        st.rerun()
    if t3.button("Inflation", use_container_width=True):
        st.session_state["explainer_topic"] = "What causes economic inflation"
        st.rerun()
    if t4.button("Public-Key Encryption", use_container_width=True):
        st.session_state["explainer_topic"] = "Public-key cryptography"
        st.rerun()

    topic = st.text_input(
        "What complex topic would you like explained?",
        value=st.session_state["explainer_topic"],
        placeholder="e.g., Quantum computing, Docker containers, DNS, Photosynthesis...",
    )
    st.session_state["explainer_topic"] = topic

    level_options = list(config.EXPLAINER_LEVELS.keys())
    level = st.radio(
        "Difficulty Level",
        options=level_options,
        format_func=lambda k: config.EXPLAINER_LEVELS[k]["label"],
        horizontal=True,
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        include_examples = st.checkbox("Include real-world examples & analogies", value=True)
    with c2:
        focus_context = st.text_input(
            "Optional focus (e.g., 'for a high-school student' or 'in web apps')",
            placeholder="Optional context...",
        )

    if st.button("💡 Explain Concept", type="primary", use_container_width=True):
        with st.spinner(f"Creating {level} explanation with `{selected_model}`..."):
            result = explain_concept(
                client=get_client(),
                model=selected_model,
                topic=topic,
                level=level,
                include_examples=include_examples,
                focus_context=focus_context,
            )
        st.session_state["last_explanation"] = result
        if result.success:
            st.session_state["stats"]["explanations"] += 1

    last_result = st.session_state.get("last_explanation")
    if last_result is not None:
        if last_result.success:
            st.markdown(f"### {last_result.topic} ({last_result.level} Mode)")
            st.caption(f"Explained in {last_result.duration_seconds}s using `{selected_model}`")
            with st.container(border=True):
                st.markdown(last_result.explanation)
            st.download_button(
                "⬇️ Download Explanation (.md)",
                data=last_result.explanation,
                file_name="concept_explanation.md",
                mime="text/markdown",
            )
        else:
            st.error(last_result.error)


def render_model_manager_page(status: OllamaStatus) -> None:
    """Render the Local Model Management and Ollama setup page."""
    st.markdown("## 🛠️ Local Model Manager")
    st.caption("Inspect your local Ollama server, switch SLMs, or follow beginner setup commands.")

    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(
            f'<div class="slm-badge-row">'
            f'{render_status_badge(status.running)}'
            f'<span class="slm-badge">Endpoint: {html.escape(status.base_url)}</span>'
            f'<span class="slm-badge">Selected: {html.escape(st.session_state["selected_model"])}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with c2:
        if st.button("🔄 Check Ollama Now", use_container_width=True, type="primary"):
            st.rerun()

    st.write("")

    with st.expander("⚙️ Change Local Ollama Server URL (Advanced)"):
        new_url = st.text_input(
            "Ollama Base URL",
            value=st.session_state["ollama_base_url"],
            help="Default is http://localhost:11434",
        )
        if st.button("Save Server URL"):
            st.session_state["ollama_base_url"] = new_url.strip().rstrip("/") or config.DEFAULT_OLLAMA_BASE_URL
            st.rerun()

    render_model_setup_help(status, st.session_state["selected_model"])

    st.markdown("### Installed Local Models")
    if status.running and status.models:
        for model in status.models:
            col_info, col_btn = st.columns([4, 1])
            details_parts = [f"Size: **{model.size_human}**"]
            if model.parameter_size:
                details_parts.append(f"Params: **{model.parameter_size}**")
            if model.quantization:
                details_parts.append(f"Quantization: **{model.quantization}**")
            details_str = " • ".join(details_parts)
            is_active = model.name == st.session_state["selected_model"]

            with col_info:
                badge = " ✅ *(Active)*" if is_active else ""
                st.markdown(f"**`{model.name}`**{badge}  \n{details_str}")
            with col_btn:
                if st.button(
                    "Active" if is_active else "Use Model",
                    key=f"select_{model.name}",
                    disabled=is_active,
                    use_container_width=True,
                ):
                    st.session_state["selected_model"] = model.name
                    st.rerun()
            st.divider()
    elif status.running:
        st.warning(
            "Ollama is running, but no models are downloaded yet. "
            f"Run `ollama pull {config.DEFAULT_MODEL}` in your Terminal."
        )
    else:
        st.info("Start Ollama first to inspect installed models.")

    st.markdown("### Recommended Laptop-Friendly Small Language Models")
    for rec in config.RECOMMENDED_MODELS:
        installed = is_model_installed(rec.name, status.models)
        badge_text = "✅ Installed" if installed else f"Pull with: `ollama pull {rec.name}`"
        st.markdown(
            f"- **`{rec.name}`** ({rec.size_label}, {rec.ram_required}) — {rec.description}  \n"
            f"  Status: {badge_text}"
        )


def main() -> None:
    """Application bootstrap and page router."""
    st.set_page_config(
        page_title=config.APP_TITLE,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()

    st.markdown(build_theme_css(st.session_state["theme"]), unsafe_allow_html=True)

    status = get_client().check_connection()
    render_sidebar(status)

    page = st.session_state["active_page"]
    if page == "Dashboard":
        render_dashboard(status)
    elif page == "AI Chatbot":
        render_chatbot_page(status)
    elif page == "Text Summarizer":
        render_summarizer_page(status)
    elif page == "AI Writing Assistant":
        render_writing_page(status)
    elif page == "Concept Explainer":
        render_explainer_page(status)
    elif page == "Model Manager":
        render_model_manager_page(status)
    else:
        render_dashboard(status)


if __name__ == "__main__":
    main()
