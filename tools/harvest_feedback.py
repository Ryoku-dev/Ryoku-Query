#!/usr/bin/env python3
"""Export newly incorrect-voted answers to a triage queue.

The feedback buttons record verdicts, but nothing used to read them back:
20 incorrect answers accumulated unharvested between eval rounds. This tool
runs from the daily refresh, snapshots every incorrect-voted answer it has
not exported before, fetches the question text through the bot's own Discord
token, and appends them to /var/lib/nero/triage/queue.jsonl for the next
card/eval round. It never writes cards or cases itself — a human (or agent)
triages the queue into data/support.json and eval/cases/real.json.

State: /var/lib/nero/triage/exported.json holds the answer ids already
exported, so re-runs are cheap and idempotent.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

EPOCH_MS = 1_420_070_400_000
UA = "DiscordBot (https://ryoku.dev, 1.0)"


def snowflake_day(message_id: int) -> str:
    ms = (message_id >> 22) + EPOCH_MS
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"')
    return env


def fetch_message(token: str, channel_id: str, message_id: int) -> dict | None:
    url = f"https://discord.com/api/v10/channels/{channel_id}/messages/{message_id}"
    request = urllib.request.Request(
        url, headers={"Authorization": f"Bot {token}", "User-Agent": UA}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 429:
                try:
                    wait = float(json.loads(error.read()).get("retry_after", 2))
                except (ValueError, json.JSONDecodeError):
                    wait = 2.0
                time.sleep(min(wait + 0.5, 10))
                continue
            return None
        except (OSError, json.JSONDecodeError):
            return None
    return None


def fetch_thread_question(token: str, thread_id: int) -> str | None:
    """A help-forum request id can be the thread channel itself."""
    request = urllib.request.Request(
        f"https://discord.com/api/v10/channels/{thread_id}",
        headers={"Authorization": f"Bot {token}", "User-Agent": UA},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            channel = json.load(response)
    except (urllib.error.HTTPError, OSError, json.JSONDecodeError):
        return None
    if channel.get("type") != 11:
        return None
    name = str(channel.get("name", "")).strip()
    messages = fetch_message_list(token, str(thread_id))
    starter = messages[-1].get("content", "") if messages else ""
    return f"[help-thread: {name}] {starter}".strip()


def fetch_message_list(token: str, channel_id: str) -> list[dict]:
    request = urllib.request.Request(
        f"https://discord.com/api/v10/channels/{channel_id}/messages?limit=5",
        headers={"Authorization": f"Bot {token}", "User-Agent": UA},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.load(response)
            return data if isinstance(data, list) else []
    except (urllib.error.HTTPError, OSError, json.JSONDecodeError):
        return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("/var/lib/nero/nero-feedback.sqlite3"))
    parser.add_argument("--env", type=Path, default=Path("/etc/nero/nero.env"))
    parser.add_argument("--state-dir", type=Path, default=Path("/var/lib/nero/triage"))
    parser.add_argument("--limit", type=int, default=50, help="max new exports per run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.db.is_file():
        print(f"no feedback db at {args.db}", file=sys.stderr)
        return 1
    env = load_env(args.env)
    token = env.get("TOKEN", "")
    channel = env.get("SUPPORT_CHANNEL_ID", "")
    if not token or not channel:
        print("TOKEN/SUPPORT_CHANNEL_ID missing from env", file=sys.stderr)
        return 1

    args.state_dir.mkdir(parents=True, exist_ok=True)
    exported_path = args.state_dir / "exported.json"
    exported: set[int] = set()
    if exported_path.is_file():
        exported = set(json.loads(exported_path.read_text(encoding="utf-8")))

    connection = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        """
        SELECT DISTINCT a.answer_message_id, a.request_message_id,
               a.decision_kind, a.card_id, a.model_route
        FROM feedback f
        JOIN answers a ON a.answer_message_id = f.answer_message_id
        WHERE f.verdict = 'incorrect'
        ORDER BY a.answer_message_id
        """
    ).fetchall()
    connection.close()

    fresh = [row for row in rows if int(row["answer_message_id"]) not in exported]
    fresh = fresh[: max(0, args.limit)]
    if not fresh:
        print("triage: no new incorrect-voted answers")
        return 0

    queue_path = args.state_dir / "queue.jsonl"
    written = 0
    with queue_path.open("a", encoding="utf-8") as queue:
        for row in fresh:
            answer_id = int(row["answer_message_id"])
            request_id = int(row["request_message_id"])
            question = None
            message = fetch_message(token, channel, request_id)
            if message is not None:
                question = str(message.get("content", ""))[:1000]
            else:
                question = fetch_thread_question(token, request_id)
            answer = fetch_message(token, channel, answer_id)
            record = {
                "answer_message_id": answer_id,
                "request_message_id": request_id,
                "day": snowflake_day(answer_id),
                "decision_kind": row["decision_kind"],
                "card_id": row["card_id"],
                "model_route": row["model_route"],
                "question": question,
                "answer": str(answer.get("content", ""))[:1500] if answer else None,
                "triaged": False,
            }
            if args.dry_run:
                print(json.dumps(record, ensure_ascii=False)[:200])
            else:
                queue.write(json.dumps(record, ensure_ascii=False) + "\n")
                exported.add(answer_id)
            written += 1
            time.sleep(0.4)

    if not args.dry_run:
        exported_path.write_text(
            json.dumps(sorted(exported), ensure_ascii=False), encoding="utf-8"
        )
    print(f"triage: exported {written} new incorrect-voted answers to {queue_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
