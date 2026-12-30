"""Recent-conversation context + per-thread gate state.

Two jobs:

* :func:`fetch_context` — "what has been said lately", oldest → newest: the replies of
  the thread the trigger message lives in **plus** the recent messages of the channel
  itself, merged and de-duplicated. Slack is fetched straight from the Web API with the
  bot token (the adapter's cached helper is kept as a fallback), because that path is
  observable and testable from a shell — the adapter path silently returned nothing in
  the first live run and the gate decided on a single message.
* :class:`ThreadState` — durable per-thread memory: how many prompts were posted, how
  many were answered, how many expired unanswered, and whether one is pending right now.
  A small JSON file, atomically rewritten, surviving gateway restarts and plugin reloads.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

DEFAULT_MAX_CHARS = 6000
DEFAULT_LIMIT = 30
SLACK_API = "https://slack.com/api/"


def thread_key(platform: str, chat_id: str, thread_id: str = "") -> str:
    """Stable key for one conversation thread (a top-level message keys on its channel)."""
    return f"{platform}:{chat_id}:{thread_id or '-'}"


def _clip(text: str, max_chars: int) -> str:
    """Keep the newest ``max_chars`` characters, on a line boundary where possible."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    clipped = text[-max_chars:]
    newline = clipped.find("\n")
    return "…\n" + (clipped[newline + 1:] if 0 <= newline < 200 else clipped)


def _clock(ts: str) -> str:
    """Slack ``ts`` (``1758….000100``) → ``HH:MM`` local, best effort."""
    try:
        seconds = float(str(ts).split(".")[0])
    except (TypeError, ValueError):
        return ""
    return time.strftime("%H:%M", time.localtime(seconds))


_TRANSCRIPT_LINE = re.compile(r"^- (?:\d{2}:\d{2} )?(.+?) \((bot|human)\): ")


def transcript_continuation(transcript: str, *, window: int = 10) -> bool:
    """True when the recent transcript is a 1:1 exchange between one human and the bot.

    Parses :func:`format_message` lines (``- HH:MM author (bot|human): text``) and
    looks at the last ``window`` of them: the bot must have spoken, and exactly one
    distinct human author must have spoken — the trigger message itself is excluded
    from the transcript, so that one human is the person continuing the exchange and
    nobody else is in the conversation. Authors are compared by transcript identity
    only (Slack ids or display names, whichever the fetch returned); no matching
    against the trigger author is attempted, because the two need not agree in form.
    """
    if window <= 0:
        return False
    parsed: list[tuple[str, str]] = []
    for line in str(transcript or "").splitlines():
        match = _TRANSCRIPT_LINE.match(line)
        if match:
            parsed.append((match.group(1), match.group(2)))
    recent = parsed[-window:]
    if not recent:
        return False
    bot_spoke = any(kind == "bot" for _author, kind in recent)
    humans = {author for author, kind in recent if kind == "human"}
    return bot_spoke and len(humans) == 1


def format_message(message: dict[str, Any]) -> str:
    """One transcript line: author, human/bot, time, text."""
    profile = message.get("user_profile") if isinstance(message.get("user_profile"), dict) else {}
    author = (
        message.get("username")
        or profile.get("display_name")
        or profile.get("real_name")
        or message.get("user")
        or message.get("bot_id")
        or "unknown"
    )
    kind = "bot" if (message.get("bot_id") or message.get("subtype") == "bot_message") else "human"
    text = " ".join(str(message.get("text") or "").split())
    when = _clock(str(message.get("ts") or ""))
    stamp = f"{when} " if when else ""
    return f"- {stamp}{author} ({kind}): {text}" if text else f"- {stamp}{author} ({kind}): [no text]"


# -- Slack Web API -------------------------------------------------------------


def read_dotenv_value(path: Path, name: str) -> Optional[str]:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == name:
            return value.strip().strip('"').strip("'") or None
    return None


def resolve_slack_token(env_name: str = "SLACK_BOT_TOKEN", *, hermes_home: Optional[Path] = None) -> Optional[str]:
    """Bot token from the process env, else ``<hermes home>/.env``."""
    value = os.environ.get(env_name)
    if value:
        return value
    home = hermes_home or Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    return read_dotenv_value(home / ".env", env_name)


def _slack_get(method: str, token: str, timeout: float, **params: Any) -> dict[str, Any]:
    """One Slack Web API GET. Raises on transport errors; returns the payload otherwise."""
    url = SLACK_API + method + "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, "")})
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https host
        payload = json.loads(response.read().decode("utf-8", "replace"))
    if not isinstance(payload, dict):
        raise ValueError(f"{method}: non-object response")
    if not payload.get("ok"):
        raise ValueError(f"{method}: {payload.get('error') or 'unknown error'}")
    return payload


def _dedupe_sorted(*groups: list[dict[str, Any]], exclude_ts: str = "") -> list[dict[str, Any]]:
    """Merge message groups by ``ts``, oldest → newest, dropping the trigger message."""
    seen: dict[str, dict[str, Any]] = {}
    for group in groups:
        for message in group or []:
            if not isinstance(message, dict):
                continue
            ts = str(message.get("ts") or "")
            if not ts or ts == exclude_ts:
                continue
            if message.get("subtype") in ("channel_join", "channel_leave", "bot_add", "bot_remove"):
                continue
            seen[ts] = message
    return [seen[ts] for ts in sorted(seen, key=lambda value: float(value or 0))]


def slack_context(
    token: str,
    *,
    channel: str,
    thread_ts: str = "",
    trigger_ts: str = "",
    thread_limit: int = DEFAULT_LIMIT,
    channel_limit: int = DEFAULT_LIMIT,
    timeout: float = 8.0,
) -> tuple[list[dict[str, Any]], list[str]]:
    """``(messages, notes)`` — thread replies + recent channel messages, merged.

    ``notes`` records what each request returned so a failure is visible in the log instead
    of silently shrinking the model's context (the first live run's transcript was empty
    and nothing said so).
    """
    notes: list[str] = []
    replies: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    if thread_ts:
        try:
            payload = _slack_get("conversations.replies", token, timeout, channel=channel, ts=thread_ts,
                                 limit=thread_limit, inclusive="true")
            replies = [m for m in payload.get("messages") or [] if isinstance(m, dict)]
            notes.append(f"replies={len(replies)}")
        except Exception as exc:  # noqa: BLE001 - context is best-effort
            notes.append(f"replies_failed={exc}")
    if channel_limit > 0:
        try:
            payload = _slack_get("conversations.history", token, timeout, channel=channel,
                                 limit=channel_limit, latest=trigger_ts or None, inclusive="true")
            history = [m for m in payload.get("messages") or [] if isinstance(m, dict)]
            notes.append(f"history={len(history)}")
        except Exception as exc:  # noqa: BLE001 - context is best-effort
            notes.append(f"history_failed={exc}")
    return _dedupe_sorted(replies, history, exclude_ts=trigger_ts)[-max(thread_limit, channel_limit):], notes


async def fetch_context(
    adapter: Any,
    event: Any,
    *,
    token: str = "",
    thread_limit: int = DEFAULT_LIMIT,
    channel_limit: int = DEFAULT_LIMIT,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> tuple[str, int, str]:
    """``(transcript, message_count, source)`` for the conversation behind ``event``.

    Source is ``slack_api`` (normal), ``adapter`` (no token: the Slack adapter's own fetch),
    ``reply_to`` (last resort) or ``none``. Never raises.
    """
    source = getattr(event, "source", None)
    channel = str(getattr(source, "chat_id", "") or "")
    trigger_ts = str(getattr(event, "message_id", "") or "")
    thread_ts = (
        str(getattr(source, "thread_id", "") or "")
        or str(getattr(event, "reply_to_message_id", "") or "")
        or trigger_ts
    )
    lines: list[str] = []
    origin = "none"

    if token and channel:
        try:
            messages, notes = await asyncio.to_thread(
                slack_context,
                token, channel=channel, thread_ts=thread_ts, trigger_ts=trigger_ts,
                thread_limit=thread_limit, channel_limit=channel_limit,
            )
            lines = [line for line in (format_message(m) for m in messages) if line]
            if lines:
                origin = "slack_api:" + ",".join(notes)
        except Exception as exc:  # noqa: BLE001 - never fatal
            origin = f"slack_api_failed:{exc}"

    if not lines:  # no token (or nothing came back): the adapter's cached helper
        fetch = getattr(adapter, "_conversations_replies_with_backoff", None)
        if callable(fetch) and channel and thread_ts:
            try:
                result = await fetch(channel, thread_ts, thread_limit + 1,
                                     str(getattr(source, "scope_id", "") or ""))
                messages = (result or {}).get("messages") if isinstance(result, dict) else None
                prior = [m for m in messages or [] if isinstance(m, dict) and str(m.get("ts") or "") != trigger_ts]
                lines = [line for line in (format_message(m) for m in prior) if line]
                if lines:
                    origin = f"adapter:{len(lines)}"
            except Exception as exc:  # noqa: BLE001 - never fatal
                origin = f"adapter_failed:{exc}"

    if not lines:  # last resort: the message this one replied to
        reply_text = " ".join(str(getattr(event, "reply_to_text", "") or "").split())
        if reply_text:
            author = getattr(event, "reply_to_author_name", None) or getattr(event, "reply_to_author_id", None) or "someone"
            lines = [f"- {author}: {reply_text}"]
            origin = "reply_to:1"

    if not lines:
        return "", 0, origin
    return _clip("\n".join(lines), max_chars), len(lines), origin


# -- per-thread state ----------------------------------------------------------


class ThreadState:
    """Per-thread memory of prompts, answers and misses. Thread-safe, atomically persisted.

    Field meanings (all wall-clock seconds unless noted):

    ``offers``        prompts posted into this thread
    ``engaged``       prompts that a participant actually answered (or direct replies)
    ``direct_replies`` direct in-thread replies sent without an options prompt
    ``missed``        prompts that expired without an answer
    ``last_offer``    when the last prompt was posted
    ``last_engaged``  when the last prompt was answered or direct reply was sent
    ``last_reply``    when the last direct reply was sent
    ``last_mode``     last active response mode ("prompt" or "reply")
    ``prompt_until``  while a prompt is pending; 0/absent when none is
    """

    def __init__(self, path: Optional[Path] = None, *, max_entries: int = 512) -> None:
        self.path = path
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if self.path is None:
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if len(self._entries) > self.max_entries:  # drop the least recently touched
                ordered = sorted(self._entries.items(), key=lambda kv: kv[1].get("last_seen", 0))
                for key, _ in ordered[: len(self._entries) - self.max_entries]:
                    self._entries.pop(key, None)
            handle = tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=str(self.path.parent), prefix=".state-", delete=False,
            )
            try:
                json.dump(self._entries, handle, ensure_ascii=False, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                handle.close()
            os.replace(handle.name, self.path)
        except OSError:
            pass

    # -- reads -----------------------------------------------------------------
    def entry(self, key: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._entries.get(key) or {})

    def count(self, key: str, field_name: str) -> int:
        raw = self.entry(key).get(field_name)
        if raw is None or isinstance(raw, bool):
            return 0
        try:
            return int(str(raw).strip())
        except (TypeError, ValueError):
            return 0

    def offers(self, key: str) -> int:
        return self.count(key, "offers")

    def engaged(self, key: str) -> int:
        return self.count(key, "engaged")

    def _seconds_since(self, key: str, field_name: str) -> Optional[float]:
        last = self.entry(key).get(field_name)
        if isinstance(last, bool) or not isinstance(last, (int, float)) or last <= 0:
            return None
        delta = time.time() - float(last)
        if delta < 0:
            return None
        return delta

    def seconds_since_offer(self, key: str) -> Optional[float]:
        return self._seconds_since(key, "last_offer")

    def seconds_since_engaged(self, key: str) -> Optional[float]:
        return self._seconds_since(key, "last_engaged")

    def seconds_since_reply(self, key: str) -> Optional[float]:
        return self._seconds_since(key, "last_reply")

    def seconds_since_bot_activity(self, key: str) -> Optional[float]:
        return self._seconds_since(key, "last_bot_activity")

    def has_recent_engagement(self, key: str, *, window: float) -> bool:
        """True only when this thread had an offer AND engagement within ``window`` seconds."""
        if window <= 0 or self.offers(key) <= 0 or self.engaged(key) <= 0:
            return False
        since = self.seconds_since_engaged(key)
        return since is not None and since <= float(window)

    def has_engagement(self, key: str) -> bool:
        """True when this thread EVER had an offer AND engagement, however long ago.

        Engagement does not expire with time: a human returning the next day (or
        later) to a thread the assistant has engaged in is continuing that
        conversation, not starting a fresh one. ``has_recent_engagement`` above
        is kept for callers/tests that still want the windowed check.
        """
        return self.offers(key) > 0 and self.engaged(key) > 0

    def prompt_pending_remaining(self, key: str) -> float:
        """Seconds a prompt is still expected to be answerable; 0 when none is pending."""
        until = self.entry(key).get("prompt_until")
        if not isinstance(until, (int, float)):
            return 0.0
        return max(0.0, float(until) - time.time())

    def prompt_id(self, key: str) -> str:
        """The clarify id of the prompt currently open in this thread ("" when none)."""
        value = self.entry(key).get("prompt_id")
        return str(value) if isinstance(value, str) else ""

    def note_prompt_id(self, key: str, prompt_id: str) -> None:
        """Attach the clarify id once the prompt is actually registered."""
        self._update(key, prompt_id=str(prompt_id or ""))

    @staticmethod
    def _pending_items(raw: Any) -> list[tuple[str, str]]:
        if not isinstance(raw, list):
            return []
        items: list[tuple[str, str]] = []
        for item in raw:
            if isinstance(item, dict):
                text = str(item.get("text") or "")
                if text:
                    items.append((text, str(item.get("message_id") or "")))
            elif isinstance(item, str) and item:
                items.append((item, ""))
        return items

    def pending_messages(self, key: str) -> list[str]:
        """Messages that arrived while the prompt was open (newest last)."""
        return [text for text, _ in self._pending_items(self.entry(key).get("held_messages"))]

    def note_pending_message(self, key: str, text: str, message_id: str = "", *, limit: int = 5) -> None:
        """Hold a message that arrived while the prompt was open.

        ``pre_gateway_dispatch`` skips it (so the gateway's pending-prompt intercept never
        sees prose and cancels the card); it is replayed once the prompt resolves.
        """
        entry = self.entry(key)
        held = [
            item for item in (entry.get("held_messages") or [])
            if isinstance(item, (str, dict))
        ]
        clean = " ".join(str(text or "").split())
        if clean:
            held.append({"text": clean[:500], "message_id": str(message_id or "")})
        self._update(key, held_messages=held[-max(1, limit):])

    def take_pending_entries(self, key: str) -> list[tuple[str, str]]:
        """Read and clear the held ``(text, message_id)`` pairs."""
        items = self._pending_items(self.entry(key).get("held_messages"))
        if items:
            self._update(key, held_messages=[])
        return items

    def take_pending_messages(self, key: str) -> list[str]:
        """Read and clear the held messages."""
        return [text for text, _ in self.take_pending_entries(key)]

    # -- writes ----------------------------------------------------------------
    def _update(self, key: str, **fields: Any) -> None:
        with self._lock:
            current = dict(self._entries.get(key) or {})
            current.update(fields)
            current["last_seen"] = time.time()
            self._entries[key] = current
            self._save()

    def note_seen(self, key: str) -> None:
        self._update(key, last_seen=time.time())

    def note_bot_activity(self, key: str) -> None:
        """Record that the bot spoke in this thread (mention, direct reply, or wake)."""
        self._update(key, last_bot_activity=time.time())

    def note_prompt_started(self, key: str, *, topic: str = "", fit: Optional[float] = None,
                            seconds: float = 300, prompt_id: str = "", trigger_text: str = "") -> None:
        """A prompt is about to be posted: mark it answerable for ``seconds``."""
        entry = self.entry(key)
        self._update(
            key,
            offers=self.count(key, "offers") + 1,
            last_offer=time.time(),
            prompt_until=time.time() + max(1.0, float(seconds)),
            prompt_id=str(prompt_id or ""),
            prompt_trigger=trigger_text[:500],
            last_topic=topic or entry.get("last_topic") or "",
            last_fit=round(float(fit), 4) if fit is not None else entry.get("last_fit"),
            last_mode="prompt",
        )

    def note_prompt_cleared(self, key: str) -> None:
        """The prompt resolved (answered, expired or could not be posted)."""
        self._update(key, prompt_until=0, prompt_id="", prompt_trigger="")

    def note_missed(self, key: str) -> None:
        self._update(key, missed=self.count(key, "missed") + 1, prompt_until=0, prompt_id="", prompt_trigger="")

    def note_engaged(self, key: str, *, choice: str = "", direct_reply: bool = False) -> None:
        entry = self.entry(key)
        now = time.time()
        try:
            prior_engaged = int(str(entry.get("engaged") or 0))
        except (TypeError, ValueError):
            prior_engaged = 0
        updates: dict[str, Any] = {
            "engaged": prior_engaged + 1,
            "last_engaged": now,
            "last_bot_activity": now,
            "last_choice": str(choice)[:120],
        }
        if direct_reply:
            try:
                prior_replies = int(str(entry.get("direct_replies") or 0))
            except (TypeError, ValueError):
                prior_replies = 0
            updates["direct_replies"] = prior_replies + 1
            updates["last_reply"] = now
            updates["last_mode"] = "reply"
        else:
            updates["prompt_until"] = 0
            updates["prompt_id"] = ""
            updates["prompt_trigger"] = ""
        self._update(key, **updates)
