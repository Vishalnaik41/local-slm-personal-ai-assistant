"""Unit and mocked integration tests for the Local SLM Personal AI Assistant."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import requests

import config
from modules.chatbot import build_chat_messages, send_chat_message
from modules.explainer import explain_concept
from modules.ollama_client import (
    ModelInfo,
    OllamaClient,
    format_bytes,
    is_model_installed,
    normalize_model_name,
)
from modules.summarizer import summarize_text
from modules.writing_assistant import assist_writing


def _mock_response(status_code: int = 200, json_data: dict | None = None) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    if status_code >= 400:
        http_err = requests.HTTPError(f"HTTP {status_code}", response=resp)
        resp.raise_for_status.side_effect = http_err
    else:
        resp.raise_for_status.return_value = None
    return resp


class TestOllamaClient(unittest.TestCase):
    """Tests for local Ollama REST API communication and error handling."""

    def test_format_bytes_and_normalization(self) -> None:
        self.assertEqual(format_bytes(0), "Unknown")
        self.assertEqual(format_bytes(512 * 1024 * 1024), "512 MB")
        self.assertEqual(format_bytes(int(1.3 * 1024 ** 3)), "1.3 GB")
        self.assertEqual(normalize_model_name("llama3.2"), "llama3.2:latest")
        self.assertEqual(normalize_model_name("llama3.2:1b"), "llama3.2:1b")

    def test_is_model_installed(self) -> None:
        models = [ModelInfo(name="llama3.2:1b"), ModelInfo(name="phi3:latest")]
        self.assertTrue(is_model_installed("llama3.2:1b", models))
        self.assertTrue(is_model_installed("phi3", models))
        self.assertFalse(is_model_installed("gemma2:2b", models))

    def test_check_connection_success(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.get.return_value = _mock_response(
            200,
            {
                "models": [
                    {
                        "name": "llama3.2:1b",
                        "size": 1321088000,
                        "details": {"parameter_size": "1.2B", "quantization_level": "Q4_K_M"},
                    }
                ]
            },
        )
        client = OllamaClient(base_url="http://localhost:11434", session=session)
        status = client.check_connection()
        self.assertTrue(status.running)
        self.assertEqual(len(status.models), 1)
        self.assertEqual(status.models[0].name, "llama3.2:1b")
        self.assertEqual(status.models[0].parameter_size, "1.2B")

    def test_check_connection_offline(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.get.side_effect = requests.ConnectionError("Connection refused")
        client = OllamaClient(session=session)
        status = client.check_connection()
        self.assertFalse(status.running)
        self.assertIn("ollama serve", status.error)

    def test_chat_timeout_and_missing_model(self) -> None:
        session = MagicMock(spec=requests.Session)
        session.post.side_effect = requests.Timeout("timed out")
        client = OllamaClient(session=session)
        res_timeout = client.chat("llama3.2:1b", [{"role": "user", "content": "hi"}], timeout=5)
        self.assertFalse(res_timeout.success)
        self.assertIn("timed out", res_timeout.error.lower())

        session.post.side_effect = None
        session.post.return_value = _mock_response(404, {"error": "model not found"})
        res_404 = client.chat("missing:1b", [{"role": "user", "content": "hi"}])
        self.assertFalse(res_404.success)
        self.assertIn("ollama pull missing:1b", res_404.error)


class TestApplicationModules(unittest.TestCase):
    """Tests for chatbot, summarizer, writing assistant, and concept explainer."""

    def _make_client_with_reply(self, reply_text: str) -> tuple[OllamaClient, MagicMock]:
        session = MagicMock(spec=requests.Session)
        session.post.return_value = _mock_response(
            200,
            {
                "model": "llama3.2:1b",
                "message": {"role": "assistant", "content": reply_text},
                "eval_count": 42,
            },
        )
        return OllamaClient(session=session), session

    def test_chatbot_flow_and_error_preserves_history(self) -> None:
        client, _ = self._make_client_with_reply("Hello! How can I help locally?")
        history, res = send_chat_message(client, "llama3.2:1b", [], "Hello!")
        self.assertTrue(res.success)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[1]["role"], "assistant")

        # Empty input rejected cleanly
        same_hist, empty_res = send_chat_message(client, "llama3.2:1b", history, "   ")
        self.assertFalse(empty_res.success)
        self.assertEqual(len(same_hist), 2)

        # Build chat messages limits history
        msgs = build_chat_messages(history, system_prompt="System", max_messages=1)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "assistant")

    def test_summarizer_modes_and_validation(self) -> None:
        client, session = self._make_client_with_reply("SLMs run locally on laptops with full privacy.")
        short_input_res = summarize_text(client, "llama3.2:1b", "Too short.")
        self.assertFalse(short_input_res.success)

        long_text = (
            "Small language models enable private AI directly on personal laptops without "
            "requiring cloud servers, expensive subscriptions, or continuous internet connectivity."
        )
        for mode in config.SUMMARY_LENGTHS:
            res = summarize_text(client, "llama3.2:1b", long_text, length_mode=mode)
            self.assertTrue(res.success)
            self.assertGreater(res.original_words, 0)
            self.assertGreater(res.summary_words, 0)
            sent_payload = session.post.call_args.kwargs["json"]
            self.assertEqual(sent_payload["model"], "llama3.2:1b")

    def test_writing_assistant_all_modes(self) -> None:
        client, _ = self._make_client_with_reply("Subject: Update\n\nDear Team, ...")
        for mode in config.WRITING_MODES:
            res = assist_writing(
                client=client,
                model="llama3.2:1b",
                mode=mode,
                text="hey team report is late",
                tone="Formal & Executive",
                email_recipient="Team",
                email_purpose="Share update",
            )
            self.assertTrue(res.success, msg=f"Mode failed: {mode}")

        bad_mode = assist_writing(client, "llama3.2:1b", "Invalid Mode", text="hello")
        self.assertFalse(bad_mode.success)

    def test_concept_explainer_levels(self) -> None:
        client, session = self._make_client_with_reply("1. **In Simple Words**\nAn API is like a waiter.")
        empty = explain_concept(client, "llama3.2:1b", "  ")
        self.assertFalse(empty.success)

        for level in config.EXPLAINER_LEVELS:
            res = explain_concept(client, "llama3.2:1b", "REST APIs", level=level, include_examples=True)
            self.assertTrue(res.success)
            self.assertEqual(res.level, level)
            sent_prompt = session.post.call_args.kwargs["json"]["messages"][1]["content"]
            self.assertIn("examples", sent_prompt.lower())


if __name__ == "__main__":
    unittest.main()
