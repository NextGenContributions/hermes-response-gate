#!/usr/bin/env python3
"""Ask the thread gate about a message from a shell.

    python3 cli.py "Our gross margin dropped 6 points after the price change"
    python3 cli.py --transcript-file thread.txt "WACC of 11% feels high for this deal"

Reads the same settings the plugin does (``plugins.entries.hermes-response-gate.settings``),
so this is the quick way to prove the decision model, the key and the two questions
work without touching Slack.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate  # noqa: E402  (sibling module, loaded after sys.path tweak)

SETTINGS_KEY = "hermes-response-gate"


def _settings() -> dict:
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly() or {}
        entry = ((cfg.get("plugins") or {}).get("entries") or {}).get(SETTINGS_KEY) or {}
        values = entry.get("settings") or {}
        return values if isinstance(values, dict) else {}
    except Exception:  # noqa: BLE001 - standalone use without a Hermes install
        return {}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Ask the hermes-response-gate thread gate about one message.")
    parser.add_argument("message", nargs="*", help="the newest message in the thread")
    parser.add_argument("--transcript", default="", help="earlier thread messages, one per line")
    parser.add_argument("--transcript-file", default="", help="read the transcript from a file")
    parser.add_argument("--author", default="cli", help="author of the newest message")
    parser.add_argument("--prior-offers", type=int, default=0, help="prior offers posted in this thread")
    parser.add_argument("--prior-engaged", type=int, default=0, help="prior engagements in this thread")
    parser.add_argument("--engaged-ago", type=float, default=None, help="seconds since last engagement in this thread")
    args = parser.parse_args(argv[1:])

    text = " ".join(args.message).strip() or "Our cloud spend is up 40% quarter over quarter."
    transcript = args.transcript
    if args.transcript_file:
        transcript = Path(args.transcript_file).expanduser().read_text(errors="replace")
    settings = _settings()
    api_key, where = gate.resolve_api_key(str(settings.get("api_key_env") or "OPENROUTER_API_KEY"))
    engine = gate.Gate(
        model=str(settings.get("decision_model") or gate.DEFAULT_MODEL),
        base_url=str(settings.get("base_url") or gate.DEFAULT_BASE_URL),
        api_key=api_key or "",
        expertise=str(settings.get("expertise") or gate.DEFAULT_EXPERTISE),
        threshold=float(settings.get("threshold") or gate.DEFAULT_THRESHOLD),
        fit_threshold=float(settings.get("fit_threshold") or gate.DEFAULT_THRESHOLD),
        engaging_threshold=float(settings.get("engaging_threshold") or gate.DEFAULT_ENGAGING_THRESHOLD),
        reply_threshold=float(settings.get("reply_threshold") or gate.DEFAULT_REPLY_THRESHOLD),
        fail_open=str(settings.get("fail_mode") or "open").lower() != "closed",
        timeout=float(settings.get("timeout_seconds") or 10),
        log_path=None,
    )
    reply_window = float(settings.get("reply_window_seconds") or 1800)
    can_reply = (
        args.prior_offers > 0
        and args.prior_engaged > 0
        and args.engaged_ago is not None
        and args.engaged_ago <= reply_window
    )
    decision = engine.evaluate(
        text, platform="cli", source="cli", user_id=args.author,
        transcript=transcript, transcript_messages=len(transcript.splitlines()) if transcript else 0,
        prior_offers=args.prior_offers, prior_engaged=args.prior_engaged,
        seconds_since_engaged=args.engaged_ago, can_reply=can_reply,
    )
    print(json.dumps({"key_from": where, **decision.to_log()}, indent=2, ensure_ascii=False))
    return 0 if decision.decided_by == "model" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
