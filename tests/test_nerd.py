"""Nerd bridge contract: the client, the button handler gating, the embed."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from feedback import FeedbackStore
from src.agent.nerd import NerdClient, NerdResult
from src.handlers.nerd_button import nerd_embed


class NerdClientTests(unittest.TestCase):
    def test_unconfigured_is_disabled_not_error(self):
        result = NerdClient("", "").ask("q")
        self.assertEqual(result.status, "disabled")

    def test_ok_response_parses_grounded_fields(self):
        client = NerdClient("http://127.0.0.1:8420", "tok")
        payload = (
            b'{"text":"run ryoku keyboard apply","edition":"void","commit":"abc123def456",'
            b'"model":"local","grounded":true,"evidence":[{"source":"repo"}]}'
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return payload

        with patch("urllib.request.urlopen", return_value=FakeResponse()):
            import json

            with patch("json.load", return_value=json.loads(payload)):
                result = client.ask("greeter layout", edition_hint="void")
        self.assertEqual(result.status, "ok")
        self.assertTrue(result.grounded)
        self.assertEqual(result.edition, "void")
        self.assertEqual(result.evidence_count, 1)

    def test_http_503_is_disabled(self):
        import urllib.error

        client = NerdClient("http://x", "tok")
        err = urllib.error.HTTPError("http://x", 503, "unavailable", {}, None)
        with patch("urllib.request.urlopen", side_effect=err):
            result = client.ask("q")
        self.assertEqual(result.status, "disabled")


class NerdEmbedTests(unittest.TestCase):
    def test_grounded_embed_shows_edition_commit_evidence(self):
        result = NerdResult(
            "ok", text="answer", edition="void", commit="abc123def456789",
            grounded=True, evidence_count=3,
        )
        embed = nerd_embed(result, "q")
        self.assertIn("void", embed.footer.text)
        self.assertIn("abc123def456", embed.footer.text)
        self.assertIn("3 evidence", embed.footer.text)

    def test_ungrounded_embed_says_refused(self):
        result = NerdResult("ok", text="won't guess", grounded=False)
        embed = nerd_embed(result, "q")
        self.assertIn("refused to guess", embed.footer.text)

    def test_unavailable_embed_is_honest(self):
        result = NerdResult("unavailable", error="timeout")
        embed = nerd_embed(result, "q")
        self.assertIn("couldn't pick up", embed.title)
        self.assertIn("timeout", embed.description)


class NerdButtonGatingTests(unittest.TestCase):
    def test_answer_row_recovers_requester(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FeedbackStore(Path(directory) / "f.sqlite3")
            store.record_answer(
                answer_message_id=200, request_message_id=100, requester_id=7,
                decision_kind="cloud", card_id=None, model_route="cloud:m",
                source_status="not_requested",
            )
            row = store.answer_row(200)
            self.assertEqual(row["requester_id"], 7)
            self.assertEqual(row["request_message_id"], 100)
            self.assertIsNone(store.answer_row(999))


if __name__ == "__main__":
    unittest.main()
