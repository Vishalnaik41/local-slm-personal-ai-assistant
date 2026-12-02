"""Headless Streamlit UI tests covering navigation, themes, and all feature pages."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from modules.ollama_client import ModelInfo, OllamaResponse, OllamaStatus

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _online_status() -> OllamaStatus:
    return OllamaStatus(
        running=True,
        base_url="http://localhost:11434",
        models=[
            ModelInfo(
                name="llama3.2:1b",
                size_bytes=1321088000,
                size_human="1.2 GB",
                parameter_size="1.2B",
                quantization="Q4_K_M",
            )
        ],
    )


def _offline_status() -> OllamaStatus:
    return OllamaStatus(
        running=False,
        base_url="http://localhost:11434",
        models=[],
        error="Cannot connect to Ollama on localhost.",
    )


class TestStreamlitUI(unittest.TestCase):
    """End-to-end UI tests via Streamlit's AppTest runner."""

    def test_dashboard_offline_graceful_handling(self) -> None:
        with patch("modules.ollama_client.OllamaClient.check_connection", return_value=_offline_status()):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            self.assertFalse(at.exception)
            self.assertTrue(len(at.error) >= 1)

    def test_theme_toggle_and_navigation_across_all_pages(self) -> None:
        with patch("modules.ollama_client.OllamaClient.check_connection", return_value=_online_status()):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["theme"], "Dark")

            # Toggle to Light theme
            at.sidebar.radio[0].set_value("Light").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["theme"], "Light")

            # Visit every page via sidebar navigation buttons
            for page_name in (
                "AI Chatbot",
                "Text Summarizer",
                "AI Writing Assistant",
                "Concept Explainer",
                "Model Manager",
                "Dashboard",
            ):
                btn = next(b for b in at.sidebar.button if b.label == page_name)
                btn.click().run()
                self.assertFalse(at.exception, msg=f"Exception on page {page_name}")
                self.assertEqual(at.session_state["active_page"], page_name)

    def test_chatbot_summarizer_writing_explainer_ui_flows(self) -> None:
        mock_reply = OllamaResponse(
            success=True,
            content="Here is a clear local SLM test response covering all requested details.",
            model="llama3.2:1b",
            duration_seconds=0.42,
            eval_count=25,
        )
        with (
            patch("modules.ollama_client.OllamaClient.check_connection", return_value=_online_status()),
            patch("modules.ollama_client.OllamaClient.chat", return_value=mock_reply),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()

            # 1. Chatbot
            next(b for b in at.sidebar.button if b.label == "AI Chatbot").click().run()
            at.chat_input[0].set_value("Hello local assistant!").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["chat_history"]), 2)

            # Clear chat
            next(b for b in at.button if b.label == "🗑️ Clear Chat").click().run()
            self.assertEqual(len(at.session_state["chat_history"]), 0)

            # 2. Summarizer
            next(b for b in at.sidebar.button if b.label == "Text Summarizer").click().run()
            at.text_area[0].set_value(
                "Local small language models run directly on a laptop without cloud servers or paid APIs."
            ).run()
            next(b for b in at.button if b.label == "✨ Generate Summary").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state["last_summary"].success)

            # 3. Writing Assistant
            next(b for b in at.sidebar.button if b.label == "AI Writing Assistant").click().run()
            at.text_area[0].set_value("hey can u send the file asap thx").run()
            next(b for b in at.button if b.label == "🪄 Improve Writing").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state["last_writing"].success)

            # 4. Concept Explainer
            next(b for b in at.sidebar.button if b.label == "Concept Explainer").click().run()
            at.text_input[0].set_value("DNS resolution").run()
            next(b for b in at.button if b.label == "💡 Explain Concept").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state["last_explanation"].success)


if __name__ == "__main__":
    unittest.main()
