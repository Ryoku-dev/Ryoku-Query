"""Nero → Nerd Mika bridge: phone the grounded answerer on mika-agent.

The bridge is deliberately thin: one POST to the agent's admin API with the
question, the asker's edition hint (from their profile or the question), and
the recent exchange. The agent pulls the live repo, searches real evidence,
and answers; Nero renders the result as a Nerd Mika embed. No model logic
lives here — swapping local ↔ subscription is agent config, not Nero code.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class NerdResult:
    status: str  # ok | unavailable | disabled
    text: str = ""
    edition: str = ""
    commit: str = ""
    model: str = ""
    grounded: bool = False
    evidence_count: int = 0
    error: str | None = None


class NerdClient:
    def __init__(self, base_url: str, token: str, *, timeout: float = 240.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def ask(
        self,
        question: str,
        *,
        edition_hint: str = "",
        history: tuple[dict[str, str], ...] = (),
        actor: str = "nero",
    ) -> NerdResult:
        if not self.base_url or not self.token:
            return NerdResult("disabled", error="nerd bridge not configured")
        body = {
            "question": question,
            "edition_hint": edition_hint,
            "history": [
                {"role": t.get("role", "user"), "text": t.get("text", "")}
                for t in history[-6:]
            ],
        }
        request = urllib.request.Request(
            self.base_url + "/api/v1/nerd/ask",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "X-Mika-Actor": actor,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = json.loads(error.read()).get("error", "")
            except (ValueError, json.JSONDecodeError, OSError):
                pass
            if error.code == 503:
                return NerdResult("disabled", error=detail or "nerd mode disabled")
            return NerdResult("unavailable", error=detail or f"http {error.code}")
        except (OSError, TimeoutError, json.JSONDecodeError, ValueError) as error:
            return NerdResult("unavailable", error=type(error).__name__)
        return NerdResult(
            "ok",
            text=str(data.get("text", "")),
            edition=str(data.get("edition", "")),
            commit=str(data.get("commit", "")),
            model=str(data.get("model", "")),
            grounded=bool(data.get("grounded", False)),
            evidence_count=len(data.get("evidence", [])),
        )
