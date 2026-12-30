"""``hermes-response-gate`` — a thread-aware chime-in gate for Hermes.

Per inbound message in a configured chat:

1. Pull the recent conversation: thread replies **plus** recent channel messages (Slack
   Web API), so the decision model always sees the conversation, not one orphan line.
2. Ask a Decisions model (via the OpenAI-compatible Decisions API) whether the assistant's
   configured areas of expertise (or general helpfulness when unrestricted) fit this
   conversation, and whether it is worth speaking up now. **Every message is decided** —
   no time-based muting at all.
3. Chime in: a chat model drafts the offer's options for *this* conversation, the plugin
   posts them as the choice prompt (gateway clarify card: buttons on Slack) and wakes the
   agent only when someone picks one.
4. Otherwise ``{"action": "skip"}`` — dropped at ingress: no agent turn, no tokens, no reply.

While a prompt is open in a thread the card stays answerable: an answer-shaped message
resolves it; any other message is **held** (and replayed once the prompt expires) instead
of being handed to the gateway's pending-prompt intercept, which cancels the card on prose
(``gateway/run_inbound.py``: TEXT_REJECTED_PROSE -> ``_release_pending_clarify``).

Hook: ``pre_gateway_dispatch`` — the only interception point that can both drop a message
silently and keep the turn from answering it.
https://hermes-agent.nousresearch.com/docs/user-guide/features/hooks#pre_gateway_dispatch

Fail behaviour: a decision-model outage never becomes a chime. ``fail_mode: open`` leaves
the message alone (exactly as if the plugin were not installed); ``closed`` stays silent.

Revert switches, cheapest first: ``mode: off`` in the plugin settings (hook returns
immediately), or ``hermes plugins disable hermes-response-gate``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .gate import (
    ADDRESSED_INTENTS,
    DEFAULT_ENGAGING_THRESHOLD,
    DEFAULT_MODEL,
    DEFAULT_REPLY_THRESHOLD,
    DEFAULT_THRESHOLD,
    MODE_PROMPT,
    MODE_REPLY,
    MODE_SILENT,
    STYLE_CLARIFY,
    STYLE_FULL,
    STYLE_INSTRUCTIONS_TEXT,
    Gate,
    normalize_expertises,
    resolve_api_key,
)
from .options import DEFAULT_OPTIONS_MODEL, draft_options
from .prompt import ANSWERED, send_choice_prompt
from .threads import ThreadState, fetch_context, resolve_slack_token, thread_key, transcript_continuation

logger = logging.getLogger("hermes_plugins.hermes_response_gate")  # "hermes_plugins" prefix => gateway.log

DEFAULT_CHIME_QUESTION = "I can help with this thread — what would be most useful?"
DEFAULT_CHIME_OPTIONS = [
    "Fact check this claim",
    "Conduct a deep research on the topic",
    "Give your opinion about this",
    "Implement a draft",
]
SKIP_WORDS = {"skip", "no", "nope", "later", "cancel", "dismiss", "nothing"}

# clarify_gateway text outcomes we act on (plain strings: the module defines them).
_TEXT_RESOLVED = "resolved"
_TEXT_REJECTED_SELECTION = "rejected_selection"
_TEXT_NO_PENDING = "no_pending"

_PLUGIN_DIR = Path(__file__).resolve().parent
_PENDING: set[asyncio.Task] = set()
_DIRECTIVE_PATTERNS = re.compile(
    r"\b(just answer|answer me|answer (?:my|the) questions?|no options|skip the options|"
    r"stop asking|just tell me|answer directly)\b",
    re.IGNORECASE,
)
_REACTION_COOLDOWN_SECONDS = 3600.0
_reaction_state = {"retry_after": 0.0}
_reaction_lock = threading.Lock()


def _hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


def _profile_name(ctx: Any) -> str:
    """The active Hermes profile name — the default assistant name for this install.

    Prefers ``ctx.profile_name`` (the host's own resolution: ``default`` or the
    ``profiles/<name>`` id), then ``HERMES_PROFILE_NAME``/``HERMES_PROFILE``, then the
    ``HERMES_HOME`` path itself. Works without a host context (unit tests, old hosts).
    """
    name = getattr(ctx, "profile_name", None)
    if callable(name):
        try:
            name = name()
        except Exception:  # noqa: BLE001 - identity lookup must never break registration
            name = None
    name = str(name or "").strip()
    if name and name != "custom":
        return name
    for env_name in ("HERMES_PROFILE_NAME", "HERMES_PROFILE"):
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    home = _hermes_home()
    if home.parent.name == "profiles" and home.name:
        return home.name
    return "default"


def _as_text(value: Any) -> str:
    """Plain text of a message that may be a string or a multimodal content-part list."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if isinstance(item, (str, int)) and str(item)]
    return []


def _platform_name(platform: Any) -> str:
    return str(getattr(platform, "value", platform) or "")


def _note_root_activity(state: ThreadState, source: Any, message_id: str) -> None:
    """A top-level wake is keyed on the channel, but Slack replies key on the root timestamp."""
    if message_id and getattr(source, "thread_id", "") in (None, "", message_id):
        state.note_bot_activity(thread_key(_platform_name(source.platform), source.chat_id, message_id))


def _is_top_level(source: Any, message_id: str) -> bool:
    return bool(message_id) and getattr(source, "thread_id", "") in (None, "", message_id)


def _note_root_engagement(
    state: ThreadState, source: Any, message_id: str, *, choice: str = "", direct_reply: bool = False
) -> None:
    """Mirror a top-level engagement onto the thread key Slack follow-ups will use.

    The root post is keyed on the channel (``…:-``) while its thread replies key on
    the root ts, so without this mirror the next message in the thread sees no
    engagement, no bot activity, and ``can_reply=False`` — and gets a choice card
    mid-conversation. Bot-activity alone is not enough: ``has_recent_engagement``
    and the model's ``assistant_previously_engaged_in_thread`` both read the engaged stamps.
    """
    if _is_top_level(source, message_id):
        state.note_engaged(
            thread_key(_platform_name(source.platform), source.chat_id, message_id),
            choice=choice, direct_reply=direct_reply,
        )


_WAKE_RETRY_DELAYS_SECONDS = (5.0, 15.0, 30.0, 60.0, 120.0, 300.0)
_WAKE_PERMANENT_REASONS = frozenset({"not_found", "invalid_params"})


async def _deliver_wake_with_retries(adapter: Any, source: Any, text: str) -> None:
    """Deliver a wake, retrying refused admissions (e.g. session busy) with backoff.

    ``deliver_wake`` raises ``WakeNotAccepted`` when the session cannot admit the
    turn yet; a follow-up sent while a long task runs must not be dropped just
    because the first admission raced the busy session. Runs in a spawned task,
    so the backoff never stalls ingress. The window covers ~9 minutes of refusal
    (busy sessions clear on their own — see ``gateway/wake.py``); a refusal proven
    permanent (``not_found`` / ``invalid_params``, or ``exc.permanent``) aborts at
    once instead of burning the whole window.
    """
    from gateway.wake import deliver_wake

    delays = list(_WAKE_RETRY_DELAYS_SECONDS)
    while True:
        try:
            await deliver_wake(adapter, text=text, source=source, notification_category="result")
            return
        except Exception as exc:
            if getattr(exc, "permanent", False) or getattr(exc, "reason", None) in _WAKE_PERMANENT_REASONS:
                raise
            if not delays:
                raise
            await asyncio.sleep(delays.pop(0))


def _session_busy(gateway: Any, adapter: Any, source: Any) -> bool:
    """True when the session behind ``source`` is running a turn right now.

    Reads the adapter's ``_active_sessions`` guard map (the same map the busy
    handler consults) keyed by the gateway's own session key. Any missing piece
    (no keyer, no map) reads as not busy — the wake path then behaves exactly as
    before, with FIFO admission / refusal retries covering the busy case.
    """
    if adapter is None:
        return False
    keyer = getattr(gateway, "_session_key_for_source", None)
    if not callable(keyer):
        return False
    try:
        session_key = keyer(source)
    except Exception:  # noqa: BLE001 - busy detection must never break dispatch
        return False
    active = getattr(adapter, "_active_sessions", None)
    return isinstance(active, dict) and bool(session_key) and session_key in active


def _busy_mode_interrupt(gateway: Any, source: Any) -> bool:
    """True when the gateway's busy-input mode for ``source`` is ``interrupt``.

    A normal (non-internal) message dispatched while a turn runs is then handled
    by the gateway's busy handler: the running turn is interrupted and the new
    message queued as the next turn — the same thing tagging the bot achieves.
    Internal wakes (``deliver_wake``) explicitly never interrupt. Missing
    resolver reads as not-interrupt (coalescing path), the safe default.
    """
    getter = getattr(gateway, "_effective_busy_input_mode", None)
    if not callable(getter):
        return False
    try:
        return str(getter(source) or "").strip().lower() == "interrupt"
    except Exception:  # noqa: BLE001 - busy-mode lookup must never break dispatch
        return False


class _EventView:
    """The bits of a ``MessageEvent`` the context fetcher needs, for a replayed message."""

    def __init__(self, source: Any, text: str, message_id: str = "") -> None:
        self.source = source
        self.text = text
        self.message_id = str(message_id or "")
        self.reply_to_text = ""
        self.reply_to_message_id = ""
        self.reply_to_author_name = ""
        self.reply_to_author_id = ""


def map_choice(answer: str, options: list[str]) -> Optional[str]:
    """Typed answer → option text. ``None`` means "they asked to be left alone"."""
    raw = str(answer or "")
    if raw == "\x00skipped":
        return None
    if raw.startswith("\x00"):
        raw = raw[1:]
    text = " ".join(raw.split())
    if not text:
        return None
    if text.casefold() in SKIP_WORDS:
        return None
    if text.isdigit():
        index = int(text)
        if 1 <= index <= len(options):
            return options[index - 1]
    for option in options:
        if text.casefold() == option.casefold():
            return option
    return text  # free text (the chat's own "Other" row)


def _num(value: Any, default: Any, cast: Any) -> Any:
    """Coerce a numeric setting without treating 0/0.0 as missing."""
    if value is None or isinstance(value, bool):
        return cast(default)
    if isinstance(value, str) and not value.strip():
        return cast(default)
    try:
        return cast(value)
    except (TypeError, ValueError):
        return cast(default)


class _Settings:
    """Plugin settings, read once at register() time (``plugins.entries.hermes-response-gate.settings``)."""

    def __init__(self, ctx: Any) -> None:
        get = ctx.get_config
        # "model" is a reserved plugin-settings root (hermes_cli.plugins_state), so the key is
        # decision_model; the path is still plugins.entries.hermes-response-gate.settings.decision_model.
        self.model = str(get("decision_model", DEFAULT_MODEL) or DEFAULT_MODEL)
        self.options_model = str(get("options_model", DEFAULT_OPTIONS_MODEL) or DEFAULT_OPTIONS_MODEL)
        self.base_url = str(get("base_url", "https://openrouter.ai") or "https://openrouter.ai")
        self.api_key_env = str(get("api_key_env", "OPENROUTER_API_KEY") or "OPENROUTER_API_KEY")
        self.slack_token_env = str(get("slack_token_env", "SLACK_BOT_TOKEN") or "SLACK_BOT_TOKEN")
        self.platforms = {item.lower() for item in _strings(get("platforms", ["slack"]))}
        self.chat_ids = set(_strings(get("chat_ids", [])))
        self.mode = str(get("mode", "chime") or "chime").strip().lower()
        raw_expertises = get("expertises", None)
        raw_legacy = get("expertise", None)
        self._deprecated_expertise_used = False
        if raw_expertises is not None:
            self.expertises = normalize_expertises(raw_expertises)
        elif raw_legacy is not None and str(raw_legacy).strip():
            self.expertises = normalize_expertises(raw_legacy)
            self._deprecated_expertise_used = True
        else:
            self.expertises = []
        self.chime_question = str(get("chime_question", DEFAULT_CHIME_QUESTION) or DEFAULT_CHIME_QUESTION)
        self.chime_options = _strings(get("chime_options", DEFAULT_CHIME_OPTIONS)) or list(DEFAULT_CHIME_OPTIONS)
        self.options_count = _num(get("options_count", 4), 4, int)
        self.options_max_tokens = _num(get("options_max_tokens", 2000), 2000, int)
        self.options_timeout = _num(get("options_timeout_seconds", 20), 20.0, float)
        self.threshold = _num(get("threshold", DEFAULT_THRESHOLD), DEFAULT_THRESHOLD, float)
        self.fit_threshold = _num(get("fit_threshold", DEFAULT_THRESHOLD), DEFAULT_THRESHOLD, float)
        self.engaging_threshold = _num(get("engaging_threshold", DEFAULT_ENGAGING_THRESHOLD), DEFAULT_ENGAGING_THRESHOLD, float)
        self.reply_threshold = _num(get("reply_threshold", DEFAULT_REPLY_THRESHOLD), DEFAULT_REPLY_THRESHOLD, float)
        self.continuation_threshold = _num(get("continuation_threshold", 0.6), 0.6, float)
        self.reply_window_seconds = _num(get("reply_window_seconds", 1800), 1800.0, float)
        self.reply_min_gap_seconds = _num(get("reply_min_gap_seconds", 10), 10.0, float)
        self.continuation_window_messages = _num(get("continuation_window_messages", 10), 10, int)
        self.wake_busy_wait_seconds = _num(get("wake_busy_wait_seconds", 1800), 1800.0, float)
        self.wake_busy_poll_seconds = _num(get("wake_busy_poll_seconds", 2.0), 2.0, float)
        self.profile_name = _profile_name(ctx)
        configured_names = [n.strip() for n in _strings(get("bot_names", None)) if n.strip()]
        self.bot_names = configured_names or ([self.profile_name] if self.profile_name else [])
        configured_patterns = [p.strip() for p in _strings(get("mention_patterns", [])) if p.strip()]
        # Empty = derive the deliberate-mention phrases from the bot's own name.
        self.mention_patterns = configured_patterns or [
            phrase for n in self.bot_names for phrase in (f"hey {n}", f"{n},")
        ]
        self.bot_user_id = str(get("bot_user_id", "") or "").strip()
        raw_react = get("enable_reactions", True)
        self.enable_reactions = (
            str(raw_react).strip().lower() not in ("false", "0", "no")
            if isinstance(raw_react, str)
            else bool(True if raw_react is None else raw_react)
        )
        self.reaction_emoji = str(get("reaction_emoji", "eyes") or "eyes").strip(":").strip() or "eyes"
        self.recent_thread_messages = _num(get("recent_thread_messages", 30), 30, int)
        self.recent_channel_messages = _num(get("recent_channel_messages", 30), 30, int)
        self.max_transcript_chars = _num(get("max_transcript_chars", 6000), 6000, int)
        self.prompt_timeout = _num(get("prompt_timeout_seconds", 300), 300.0, float)
        self.fail_mode = str(get("fail_mode", "open") or "open").strip().lower()
        self.bypass_prefixes = tuple(_strings(get("bypass_prefixes", ["/"])))
        self.timeout = _num(get("timeout_seconds", 10), 10.0, float)
        log_path = str(get("log_path", "") or "")
        self.log_path = Path(log_path).expanduser() if log_path else _hermes_home() / "logs" / "hermes-response-gate.jsonl"
        state_path = str(get("state_path", "") or "")
        self.state_path = Path(state_path).expanduser() if state_path else _PLUGIN_DIR / "thread-state.json"

    @property
    def bot_display_name(self) -> str:
        """Name the wake prompts and gate hints call the assistant."""
        return self.bot_names[0] if self.bot_names else self.profile_name

    @property
    def expertise_label(self) -> str:
        return ", ".join(self.expertises) if self.expertises else "general"

    @property
    def fail_open(self) -> bool:
        return self.fail_mode != "closed"

    def platform_gated(self, platform: Any) -> bool:
        return _platform_name(platform).lower() in self.platforms

    def chat_gated(self, chat_id: str) -> bool:
        if not self.chat_ids:
            return True
        return chat_id in self.chat_ids


def _adapter_for(gateway: Any, source: Any) -> Any:
    """The adapter that owns *source*'s chat, or None (context then comes from the API only)."""
    getter = getattr(gateway, "_delivery_adapter_for", None)
    if callable(getter):
        try:
            adapter = getter(source)
        except Exception:  # noqa: BLE001 - adapter lookup is best-effort
            adapter = None
        if adapter is not None:
            return adapter
    adapters = getattr(gateway, "adapters", None)
    if isinstance(adapters, dict):
        try:
            return adapters.get(getattr(source, "platform", None))
        except TypeError:
            return None
    return None


def _is_for_me(event: Any, settings: _Settings) -> bool:
    """True when the message directly addresses the bot by Slack mention, phrase, or adapter flag."""
    if getattr(event, "reply_expected", None) is True or getattr(event, "is_mentioned", False):
        return True
    meta = getattr(event, "metadata", None)
    if isinstance(meta, dict) and meta.get("is_mentioned"):
        return True
    text = _as_text(getattr(event, "text", ""))
    if not text:
        return False
    if settings.bot_user_id and re.search(rf"<@{re.escape(settings.bot_user_id)}(?:\|[^>]*)?>", text):
        return True
    lowered = text.casefold()
    return any(pattern.casefold() in lowered for pattern in settings.mention_patterns)


async def _fire_reaction(*, adapter: Any, source: Any, event: Any, settings: _Settings, key: str) -> None:
    """Best-effort, fire-and-forget reaction on engage (`prompt` or `reply`)."""
    if not settings.enable_reactions or adapter is None:
        return
    add_reaction = getattr(adapter, "_add_reaction", None)
    if not callable(add_reaction):
        return
    chat_id = str(getattr(source, "chat_id", "") or "")
    msg_id = str(getattr(event, "message_id", "") or "")
    if not chat_id or not msg_id:
        return
    with _reaction_lock:
        if time.monotonic() < _reaction_state["retry_after"]:
            logger.debug("hermes-response-gate: reaction %s skipped (cooldown) in thread=%s", settings.reaction_emoji, key)
            return
    team_id = str(getattr(source, "scope_id", "") or "")
    try:
        try:
            ok = await add_reaction(chat_id, msg_id, settings.reaction_emoji, team_id=team_id)
        except TypeError:
            ok = await add_reaction(chat_id, msg_id, settings.reaction_emoji)
        if ok is False:
            with _reaction_lock:
                _reaction_state["retry_after"] = time.monotonic() + _REACTION_COOLDOWN_SECONDS
            logger.warning(
                "hermes-response-gate: reactions disabled for 1h: Slack rejected reactions.add for this bot "
                "(missing the `reactions:write` scope). Add it at https://api.slack.com/apps → OAuth & "
                "Permissions → Bot Token Scopes, then reinstall the app."
            )
            return
        with _reaction_lock:
            _reaction_state["retry_after"] = 0.0
    except Exception as exc:  # noqa: BLE001 - reaction must never break dispatch
        with _reaction_lock:
            _reaction_state["retry_after"] = time.monotonic() + _REACTION_COOLDOWN_SECONDS
        logger.warning(
            "hermes-response-gate: reactions disabled for 1h: reactions.add raised (%s) in thread=%s",
            exc, key,
        )


def build_work_directive(
    settings: _Settings,
    decision: Any,
    *,
    chosen: str,
    transcript: str,
    trigger_text: str,
    author: str = "",
    chat_name: str = "",
    also_said: Optional[list[str]] = None,
    bot_name: str = "",
    style: str = STYLE_FULL,
) -> str:
    """The wake message the agent gets once a choice was picked: do that, in this thread."""
    bot_name = bot_name or settings.bot_display_name
    meanwhile = ""
    if also_said:
        lines = "\n".join(f"- {item}" for item in also_said)
        meanwhile = f"\nWhile the prompt was open the thread also said:\n{lines}\n"
    style_note = STYLE_INSTRUCTIONS_TEXT.get(style, STYLE_INSTRUCTIONS_TEXT[STYLE_FULL])
    label = settings.expertise_label
    return (
        f"[hermes-response-gate gate · {label} chime-in accepted]\n"
        f"Someone in this Slack thread just picked your offer: \"{chosen}\".\n"
        f"You are {bot_name}, replying in the thread. Do that one thing now, grounded in the "
        f"conversation below, and answer in this thread.\n\n"
        f"Rules:\n"
        f"- Stay inside the chosen scope. Do not ask again, do not offer other options.\n"
        f"- Style: {style_note}\n"
        f"- For a fact check or research: say what you verified and cite the source; where you "
        f"cannot verify a number, say what you would need instead of guessing.\n"
        f"- Do not mention this gate, the decision model or the offer.\n"
        f"{meanwhile}\n"
        f"Recent conversation (oldest → newest):\n{transcript or '(no earlier messages fetched)'}\n\n"
        f"Trigger message from {author or 'a participant'}: \"{trigger_text}\"\n"
        f"{f'Chat: {chat_name}' if chat_name else ''}\n"
        f"Gate note: {label} chime-in; decision model {settings.model}."
    )


def build_reply_directive(
    settings: _Settings,
    decision: Any,
    *,
    transcript: str,
    trigger_text: str,
    author: str = "",
    chat_name: str = "",
    bot_name: str = "",
    style: str = STYLE_FULL,
    also_said: Optional[list[str]] = None,
) -> str:
    """The wake message for a direct in-thread reply (no options prompt)."""
    bot_name = bot_name or settings.bot_display_name
    del decision
    style_note = STYLE_INSTRUCTIONS_TEXT.get(style, STYLE_INSTRUCTIONS_TEXT[STYLE_FULL])
    label = settings.expertise_label
    topic_phrase = f"an active {label} conversation" if settings.expertises else "an active conversation"
    task = "Answer the newest message directly in this thread, grounded in the conversation below."
    meanwhile = ""
    if also_said:
        lines = "\n".join(f"- {item}" for item in also_said)
        meanwhile = (
            f"\nMessages that arrived while the session was busy (oldest first; the newest "
            f"message below supersedes them — answer it, using these only as context, in one reply):\n{lines}\n"
        )
    if _DIRECTIVE_PATTERNS.search(trigger_text):
        task = (
            "If the newest message only asks you to answer directly, re-read this Slack thread and "
            "answer the newest unanswered substantive user question before that instruction. "
            "An options card is not an answer. Do not just acknowledge the instruction or ask the user "
            "to repeat the question. If the newest message includes a substantive request, answer it directly."
        )
    return (
        f"[hermes-response-gate gate · {label} direct reply]\n"
        f"You are {bot_name}, continuing {topic_phrase} in this Slack thread.\n"
        f"{task}\n\n"
        f"Rules:\n"
        f"- Reply directly. Do not post an options list, do not ask \"what would you like\", and do not offer choices.\n"
        f"- Style: {style_note}\n"
        f"- For a fact check or research: say what you verified and cite the source; where you "
        f"cannot verify a number, say what you would need instead of guessing.\n"
        f"- Never mention this gate, the decision model, or the reply mode.\n\n"
        f"{meanwhile}"
        f"Recent conversation (oldest → newest):\n{transcript or '(no earlier messages fetched)'}\n\n"
        f"Newest message from {author or 'a participant'}: \"{trigger_text}\"\n"
        f"{f'Chat: {chat_name}' if chat_name else ''}\n"
        f"Gate note: {label} direct reply; decision model {settings.model}."
    )


async def _eval_style(
    gate: Any, trigger_text: str, *, transcript: str = "", chosen: str = "",
) -> tuple[str, Optional[float]]:
    if gate is None:
        return STYLE_FULL, None
    detail_fn = getattr(gate, "evaluate_style_detail", None)
    if callable(detail_fn):
        style, _fb, cost = await asyncio.to_thread(
            detail_fn, trigger_text, transcript=transcript, chosen=chosen,
        )
        return style, cost
    style_fn = getattr(gate, "evaluate_style", None)
    if callable(style_fn):
        style, _fb = await asyncio.to_thread(
            style_fn, trigger_text, transcript=transcript, chosen=chosen,
        )
        return style, None
    return STYLE_FULL, None


def _apply_style_and_log(gate: Any, decision: Any, style: str, style_cost: Optional[float]) -> None:
    if hasattr(decision, "style"):
        decision.style = style
    if style_cost is not None and hasattr(decision, "cost"):
        decision.cost = (decision.cost or 0.0) + style_cost
    log_fn = getattr(gate, "log", None)
    if callable(log_fn):
        log_fn(decision)


async def send_direct_reply(
    *,
    adapter: Any,
    source: Any,
    settings: _Settings,
    state: ThreadState,
    key: str,
    decision: Any,
    transcript: str,
    trigger_text: str,
    message_id: str = "",
    gate: Any = None,
) -> bool:
    """Wake the agent to reply directly in-thread without posting an options prompt."""
    return await _send_direct_batch(
        adapter=adapter, settings=settings, state=state, key=key, gate=gate,
        entries=[{
            "source": source, "decision": decision, "transcript": transcript,
            "trigger_text": trigger_text, "message_id": message_id,
        }],
    )


async def _send_direct_batch(
    *,
    adapter: Any,
    settings: _Settings,
    state: ThreadState,
    key: str,
    entries: list[dict[str, Any]],
    gate: Any = None,
) -> bool:
    """Wake the agent once for a batch of direct-reply entries collected while busy.

    The newest entry is the trigger; earlier entries rode along in the directive
    as context, so one queued turn answers the whole burst instead of cascading
    one stale wake per message. Every entry's decision is logged exactly once:
    superseded entries as-is, the primary after its style call.
    """
    if not entries:
        return False
    primary = entries[-1]
    source = primary["source"]
    trigger_text = str(primary["trigger_text"])
    transcript = str(primary["transcript"])
    for entry in entries[:-1]:
        log_fn = getattr(gate, "log", None) if gate is not None else None
        if callable(log_fn):
            log_fn(entry["decision"])
    style, style_cost = await _eval_style(gate, trigger_text, transcript=transcript)
    if style == STYLE_CLARIFY and _DIRECTIVE_PATTERNS.search(trigger_text):
        style = STYLE_FULL
    _apply_style_and_log(gate, primary["decision"], style, style_cost)
    text = build_reply_directive(
        settings,
        primary["decision"],
        transcript=transcript,
        trigger_text=trigger_text,
        author=str(getattr(source, "user_name", "") or getattr(source, "user_id", "") or ""),
        chat_name=str(getattr(source, "chat_name", "") or ""),
        bot_name=settings.bot_display_name,
        style=style,
        also_said=[str(entry["trigger_text"]) for entry in entries[:-1]] or None,
    )
    # Record engagement BEFORE the wake: deliver_wake can block for minutes behind
    # a busy session (or refuse admission outright), and follow-ups arriving in
    # that window must already see this thread as engaged. Recording only after
    # a successful wake was the Dec-22 bug: every mid-task follow-up read
    # can_reply=False and got a choice card instead of an answer.
    # The root-thread mirror deliberately does not stamp last_reply: the burst-gap
    # guard reads seconds_since_reply on the thread key, and a child reply sent
    # seconds after the root post must not be suppressed as a double-text burst.
    for entry in entries:
        state.note_engaged(key, choice="direct_reply", direct_reply=True)
        _note_root_engagement(
            state, entry["source"], str(entry.get("message_id") or ""),
            choice="direct_reply", direct_reply=False,
        )
    try:
        await _deliver_wake_with_retries(adapter, source, text)
    except Exception as exc:  # noqa: BLE001 - log, never raise into the task
        logger.warning("hermes-response-gate: direct reply wake failed in thread=%s: %s", key, exc)
        return False
    if len(entries) > 1:
        logger.info(
            "hermes-response-gate: coalesced %d direct replies queued while busy in thread=%s into one wake",
            len(entries), key,
        )
    return True


async def offer_choice(
    *,
    gateway: Any,
    adapter: Any,
    source: Any,
    settings: _Settings,
    state: ThreadState,
    key: str,
    decision: Any,
    transcript: str,
    trigger_text: str,
    options: list[str],
    message_id: str = "",
    replay: Any = None,
    session_key: str = "",
    gate: Any = None,
) -> Optional[str]:
    """Post the prompt, wait, and wake the agent only when someone actually answered."""
    loop = asyncio.get_running_loop()
    try:
        if not session_key:
            keyer = getattr(gateway, "_session_key_for_source", None)
            session_key = keyer(source) if callable(keyer) else ""
        answer, outcome = await asyncio.to_thread(
            send_choice_prompt, gateway, adapter, source, loop,
            question=settings.chime_question,
            choices=list(options),
            session_key=session_key,
            timeout=settings.prompt_timeout,
            on_open=lambda clarify_id: state.note_prompt_id(key, clarify_id),
        )
    except Exception as exc:  # noqa: BLE001 - a broken prompt must never break dispatch
        dropped = state.take_pending_messages(key)
        state.note_prompt_cleared(key)
        if callable(getattr(gate, "log", None)):
            gate.log(decision)
        logger.warning("hermes-response-gate: prompt failed in thread=%s: %s (held dropped=%d)", key, exc, len(dropped))
        return None

    if outcome != ANSWERED or not answer:
        if outcome in ("timed_out", "cancelled"):
            state.note_missed(key)
            held = state.take_pending_entries(key)
            if callable(getattr(gate, "log", None)):
                gate.log(decision)
            logger.info(
                "hermes-response-gate: prompt %s in thread=%s after %.0fs -> staying silent "
                "(held messages replayed: %d)",
                outcome, key, settings.prompt_timeout, len(held),
            )
            if held and callable(replay):
                held_text, held_msg_id = held[-1]
                logger.info("hermes-response-gate: replaying the newest held message: %r", held_text[:120])
                await replay(held_text, held_msg_id)
        else:
            dropped = state.take_pending_messages(key)
            state.note_prompt_cleared(key)
            if callable(getattr(gate, "log", None)):
                gate.log(decision)
            logger.warning(
                "hermes-response-gate: prompt not delivered in thread=%s (%s) -> staying silent (held dropped=%d)",
                key, outcome, len(dropped),
            )
        return None

    chosen = map_choice(answer, list(options))
    if chosen is None:  # they typed "skip" / "no" / "later"
        dropped = state.take_pending_messages(key)
        state.note_prompt_cleared(key)
        if callable(getattr(gate, "log", None)):
            gate.log(decision)
        logger.info(
            "hermes-response-gate: %r answered in thread=%s -> treated as no thanks (held dropped=%d)",
            answer, key, len(dropped),
        )
        return None

    state.note_engaged(key, choice=chosen)
    _note_root_engagement(state, source, message_id, choice=chosen)
    style, style_cost = await _eval_style(gate, trigger_text, transcript=transcript, chosen=chosen)
    _apply_style_and_log(gate, decision, style, style_cost)
    logger.info("hermes-response-gate: choice %r picked in thread=%s style=%s -> waking the agent", chosen, key, style)
    text = build_work_directive(
        settings, decision,
        chosen=chosen, transcript=transcript, trigger_text=trigger_text,
        author=str(getattr(source, "user_name", "") or getattr(source, "user_id", "") or ""),
        chat_name=str(getattr(source, "chat_name", "") or ""),
        also_said=state.take_pending_messages(key),
        bot_name=settings.bot_display_name,
        style=style,
    )
    try:
        await _deliver_wake_with_retries(adapter, source, text)
    except Exception as exc:  # noqa: BLE001 - log, never raise into the task
        logger.warning("hermes-response-gate: could not wake the agent after a choice: %s", exc)
        return None
    return chosen


def register(ctx):  # noqa: ANN001 - PluginContext
    """Wire the thread gate into the gateway."""
    settings = _Settings(ctx)
    if settings._deprecated_expertise_used:
        logger.warning("hermes-response-gate: setting 'expertise' is deprecated; use 'expertises' (list)")
    api_key, where = resolve_api_key(settings.api_key_env, hermes_home=_hermes_home())
    slack_token = resolve_slack_token(settings.slack_token_env, hermes_home=_hermes_home())
    gate = Gate(
        model=settings.model,
        base_url=settings.base_url,
        api_key=api_key or "",
        expertises=settings.expertises,
        threshold=settings.threshold,
        fit_threshold=settings.fit_threshold,
        engaging_threshold=settings.engaging_threshold,
        reply_threshold=settings.reply_threshold,
        continuation_threshold=settings.continuation_threshold,
        fail_open=settings.fail_open,
        timeout=settings.timeout,
        log_path=settings.log_path,
    )
    state = ThreadState(settings.state_path)

    if not api_key:
        logger.warning(
            "hermes-response-gate: no API key for %s (env or ~/.hermes/.env); decisions and options fall back",
            settings.api_key_env,
        )
    if not slack_token:
        logger.warning(
            "hermes-response-gate: no Slack token (%s) — conversation context falls back to the adapter",
            settings.slack_token_env,
        )
    logger.info(
        "hermes-response-gate: mode=%s decision=%s options=%s key=%s expertises=%s platforms=%s chats=%s "
        "chime=%.2f fit=%.2f reply=%.2f reply_window=%.0fs context=%d thread + %d channel prompt_timeout=%.0fs options_count=%d",
        settings.mode, settings.model, settings.options_model, where, settings.expertises or "unrestricted",
        sorted(settings.platforms) or "any", sorted(settings.chat_ids) or "any",
        settings.threshold, settings.fit_threshold, settings.reply_threshold,
        settings.reply_window_seconds, settings.recent_thread_messages,
        settings.recent_channel_messages, settings.prompt_timeout, settings.options_count,
    )

    def _bypassed(text: str) -> bool:
        stripped = text.lstrip()
        return any(stripped.startswith(prefix) for prefix in settings.bypass_prefixes if prefix)

    def _spawn(coro) -> None:
        task = asyncio.create_task(coro)
        _PENDING.add(task)
        task.add_done_callback(_PENDING.discard)

    # Direct-reply wakes coalesce per *session* while that session is busy: a
    # message arriving mid-turn keeps its 👀 ack, but instead of stacking one
    # FIFO wake per message (each frozen at decision time, each answering a
    # staler question than the last), entries collect here and a single wake —
    # newest message as trigger, earlier ones as context — goes out once the
    # session frees. The worker key is the session's own thread identity, not
    # the state key: top-level posts share a channel state key but are
    # different sessions and must never be merged into one wake.
    _direct_pending: dict[str, list[dict[str, Any]]] = {}
    _direct_workers: set[str] = set()

    async def _direct_worker(worker_key: str) -> None:
        try:
            while True:
                entries = _direct_pending.get(worker_key) or []
                if not entries:
                    return
                first = entries[0]
                waited = 0.0
                poll = max(float(settings.wake_busy_poll_seconds), 0.01)
                while waited < float(settings.wake_busy_wait_seconds) and _session_busy(
                    first["gateway"], first["adapter"], first["source"]
                ):
                    await asyncio.sleep(poll)
                    waited += poll
                if waited and _session_busy(first["gateway"], first["adapter"], first["source"]):
                    logger.info(
                        "hermes-response-gate: session still busy after %.0fs in thread=%s "
                        "-> waking anyway (%d queued), FIFO admission orders the turn",
                        waited, first["key"], len(entries),
                    )
                batch = _direct_pending.get(worker_key) or []
                _direct_pending[worker_key] = []
                if not batch:
                    return
                await _send_direct_batch(
                    adapter=batch[-1]["adapter"], settings=settings, state=state,
                    key=batch[-1]["key"], entries=batch, gate=gate,
                )
        finally:
            _direct_workers.discard(worker_key)

    def _enqueue_direct_reply(
        *, gateway: Any, adapter: Any, source: Any, key: str, decision: Any,
        transcript: str, trigger_text: str, message_id: str, worker_key: str,
    ) -> None:
        _direct_pending.setdefault(worker_key, []).append({
            "gateway": gateway, "adapter": adapter, "source": source, "key": key,
            "decision": decision, "transcript": transcript,
            "trigger_text": trigger_text, "message_id": message_id,
        })
        if worker_key not in _direct_workers:
            _direct_workers.add(worker_key)
            _spawn(_direct_worker(worker_key))

    async def _decide_and_offer(
        *, gateway: Any, adapter: Any, event: Any, source: Any, text: str,
        platform: str, chat_id: str, key: str, allow_replay: bool = True,
        pending_question: str = "",
    ) -> Optional[dict]:
        """Decide one message and, when it is worth it, post a prompt. Returns a dispatch dict."""
        message_id = str(getattr(event, "message_id", "") or "")
        answer_directly = _DIRECTIVE_PATTERNS.search(text) is not None
        transcript, transcript_messages, origin = await fetch_context(
            adapter, event,
            token=slack_token or "",
            thread_limit=settings.recent_thread_messages,
            channel_limit=0 if answer_directly and getattr(source, "thread_id", "") else settings.recent_channel_messages,
            max_chars=settings.max_transcript_chars,
        )
        if pending_question and pending_question not in transcript:
            transcript = f"{transcript}\n- Pending user question: {pending_question}".strip()
            transcript_messages += 1
        prior_offers = state.offers(key)
        prior_engaged = state.engaged(key)
        seconds_since_offer = state.seconds_since_offer(key)
        seconds_since_engaged = state.seconds_since_engaged(key)
        seconds_since_bot_activity = state.seconds_since_bot_activity(key)
        if seconds_since_bot_activity is None:
            seconds_since_bot_activity = state.seconds_since_reply(key)
        can_reply = settings.reply_window_seconds > 0 and (
            prior_engaged > 0 or seconds_since_bot_activity is not None
        )
        # Engagement is evergreen: ``reply_window_seconds`` no longer expires it
        # (0 remains the explicit off-switch for the direct-reply unlock). A
        # human returning after an overnight gap to a thread the assistant has
        # engaged in — or merely spoken in — is continuing that conversation;
        # ``seconds_since_engaged`` is logged for audit but gates nothing. The
        # prompt card remains the entry path for threads the assistant has
        # never engaged in.
        # Transcript hint independent of the state stamps: when the recent
        # window is one human talking with the bot (nobody else recently), pass
        # that to the model as state evidence for its ``continuation`` answer.
        # The model judges whether the newest message continues the exchange
        # with the assistant — which also covers windows where another human
        # spoke but the assistant is still the author's current interlocutor.
        continuation = transcript_continuation(
            transcript, window=settings.continuation_window_messages,
        )
        decision = await asyncio.to_thread(
            gate.evaluate, text,
            platform=platform,
            chat_id=chat_id,
            thread_id=str(getattr(source, "thread_id", "") or ""),
            user_id=str(getattr(source, "user_name", "") or getattr(source, "user_id", "") or ""),
            chat_name=str(getattr(source, "chat_name", "") or ""),
            transcript=transcript,
            transcript_messages=transcript_messages,
            prior_offers=prior_offers,
            prior_engaged=prior_engaged,
            seconds_since_offer=seconds_since_offer,
            seconds_since_engaged=seconds_since_engaged,
            seconds_since_bot_activity=seconds_since_bot_activity,
            can_reply=can_reply,
            transcript_continuation=continuation,
            reply_to_is_own_message=bool(getattr(event, "reply_to_is_own_message", False)),
            assistant_names=settings.bot_names,
            addressed_phrases=settings.mention_patterns,
            source="gateway_dispatch",
            defer_log=True,
        )

        if decision.decided_by != "model":
            # The decision model did not answer. Never let an outage turn into a chime storm.
            if callable(getattr(gate, "log", None)):
                gate.log(decision)
            if settings.fail_open:
                logger.warning("hermes-response-gate: decision unavailable (%s) -> normal dispatch", decision.error or "?")
                return None
            logger.warning("hermes-response-gate: decision unavailable (%s) -> silent", decision.error or "?")
            return {"action": "skip", "reason": f"hermes-response-gate: decision error ({decision.error or 'unknown'})"}

        context_note = f"context={transcript_messages}msgs({origin.split(':')[0]})"
        mode = decision.mode or (MODE_PROMPT if decision.chime else MODE_SILENT)
        if mode == MODE_SILENT and decision.chime:
            mode = MODE_PROMPT
        if answer_directly and mode != MODE_REPLY:
            mode = MODE_REPLY
            decision.mode = MODE_REPLY
            decision.chime = True
            decision.reply_clipped = False
        if mode == MODE_SILENT:
            if callable(getattr(gate, "log", None)):
                gate.log(decision)
            logger.info(
                "hermes-response-gate: mode=silent thread=%s fit=%.2f chime=%.2f reply=%.2f topic=%s %s latency=%sms (expertises=%s)",
                key, decision.fit or 0.0, decision.chime_probability or 0.0,
                decision.direct_reply_probability or 0.0, decision.topic or "-",
                context_note, decision.latency_ms, settings.expertises or "unrestricted",
            )
            return {
                "action": "skip",
                "reason": (
                    f"hermes-response-gate: fit={decision.fit:.2f} chime={decision.chime_probability:.2f} "
                    f"topic={decision.topic or 'n/a'} ({settings.expertise_label}, {transcript_messages} msgs)"
                ),
            }

        if adapter is None:
            if callable(getattr(gate, "log", None)):
                gate.log(decision)
            logger.warning("hermes-response-gate: no adapter for %s/%s; cannot respond", platform, chat_id)
            return {"action": "skip", "reason": "hermes-response-gate: no adapter for response"}

        if mode == MODE_REPLY:
            auth_fn = getattr(gateway, "_is_user_authorized_for_source", None)
            if callable(auth_fn):
                try:
                    authorized = bool(auth_fn(source))
                except Exception as exc:  # noqa: BLE001 - never break dispatch
                    logger.warning("hermes-response-gate: auth check failed in thread=%s: %s", key, exc)
                    authorized = True
                if not authorized:
                    if callable(getattr(gate, "log", None)):
                        gate.log(decision)
                    logger.info("hermes-response-gate: mode=reply unauthorized sender in thread=%s -> pass through", key)
                    return None
            since_reply = state.seconds_since_reply(key)
            if settings.reply_min_gap_seconds > 0 and since_reply is not None and since_reply < settings.reply_min_gap_seconds:
                if callable(getattr(gate, "log", None)):
                    gate.log(decision)
                logger.info(
                    "hermes-response-gate: mode=reply suppressed=burst-gap thread=%s (%.1fs < %.1fs)",
                    key, since_reply, settings.reply_min_gap_seconds,
                )
                return {"action": "skip", "reason": "hermes-response-gate: direct reply suppressed (burst-gap)"}
            _spawn(_fire_reaction(adapter=adapter, source=source, event=event, settings=settings, key=key))
            logger.info(
                "hermes-response-gate: mode=reply thread=%s fit=%.2f engaging=%.2f chime=%.2f reply=%.2f cont=%s intent=%s topic=%s %s latency=%sms cost=%s%s -> direct wake",
                key, decision.fit or 0.0, getattr(decision, "engaging", None) or 0.0,
                decision.chime_probability or 0.0,
                decision.direct_reply_probability or 0.0,
                f"{decision.continuation_probability:.2f}" if getattr(decision, "continuation_probability", None) is not None else "-",
                getattr(decision, "intent", "") or "-",
                decision.topic or "-",
                context_note, decision.latency_ms, decision.cost,
                " continuation_hint=1:1" if continuation else "",
            )
            if _session_busy(gateway, adapter, source) and _busy_mode_interrupt(gateway, source):
                # Busy + interrupt mode: do not queue an internal wake (internal
                # events never interrupt). Rewrite this message into the reply
                # directive and let normal dispatch run the gateway's busy
                # handler — the running turn is interrupted and this becomes
                # the next turn, exactly what tagging the bot achieves.
                style, style_cost = await _eval_style(gate, text, transcript=transcript)
                if style == STYLE_CLARIFY and _DIRECTIVE_PATTERNS.search(text):
                    style = STYLE_FULL
                _apply_style_and_log(gate, decision, style, style_cost)
                state.note_engaged(key, choice="direct_reply", direct_reply=True)
                _note_root_engagement(state, source, message_id, choice="direct_reply", direct_reply=False)
                directive = build_reply_directive(
                    settings, decision,
                    transcript=transcript, trigger_text=text,
                    author=str(getattr(source, "user_name", "") or getattr(source, "user_id", "") or ""),
                    chat_name=str(getattr(source, "chat_name", "") or ""),
                    bot_name=settings.bot_display_name, style=style,
                )
                logger.info(
                    "hermes-response-gate: session busy + busy_input_mode=interrupt in thread=%s "
                    "-> rewrite dispatch (interrupts the running turn like a tag)", key,
                )
                return {"action": "rewrite", "text": directive}
            raw_thread_id = str(getattr(source, "thread_id", "") or "")
            session_thread = raw_thread_id if (raw_thread_id and raw_thread_id != message_id) else message_id
            _enqueue_direct_reply(
                gateway=gateway, adapter=adapter, source=source, key=key,
                decision=decision, transcript=transcript, trigger_text=text,
                message_id=message_id,
                worker_key=f"{platform}:{chat_id}:{session_thread}",
            )
            return {
                "action": "skip",
                "reason": f"hermes-response-gate: direct {settings.expertise_label} reply",
            }

        _spawn(_fire_reaction(adapter=adapter, source=source, event=event, settings=settings, key=key))
        options, options_source, options_cost = await asyncio.to_thread(
            draft_options,
            conversation=transcript,
            trigger=text,
            expertises=settings.expertises,
            model=settings.options_model,
            base_url=settings.base_url,
            api_key=api_key or "",
            count=settings.options_count,
            max_tokens=settings.options_max_tokens,
            timeout=settings.options_timeout,
            fallback=settings.chime_options,
        )
        state.note_prompt_started(key, topic=decision.topic, fit=decision.fit, seconds=settings.prompt_timeout,
                                  trigger_text=text)
        clipped_note = " clipped=no_recent_engagement" if decision.reply_clipped else ""
        logger.info(
            "hermes-response-gate: mode=prompt thread=%s fit=%.2f chime=%.2f reply=%.2f%s topic=%s %s latency=%sms cost=%s "
            "-> options=%s%s (%.0fs window): %s",
            key, decision.fit or 0.0, decision.chime_probability or 0.0,
            decision.direct_reply_probability or 0.0, clipped_note, decision.topic or "-",
            context_note, decision.latency_ms, decision.cost,
            options_source, f" cost={options_cost}" if options_cost else "", settings.prompt_timeout,
            " / ".join(options),
        )

        async def _replay(held_text: str, held_message_id: str = "") -> None:
            if not allow_replay:
                logger.info("hermes-response-gate: held dropped=1 replay-depth in thread=%s", key)
                return
            await _decide_and_offer(
                gateway=gateway, adapter=adapter,
                event=_EventView(source, held_text, message_id=held_message_id), source=source,
                text=held_text, platform=platform, chat_id=chat_id, key=key, allow_replay=False,
            )

        _spawn(offer_choice(
            gateway=gateway, adapter=adapter, source=source, settings=settings, state=state, key=key,
            decision=decision, transcript=transcript, trigger_text=text, message_id=message_id,
            options=options, replay=_replay, gate=gate,
        ))
        return {
            "action": "skip",
            "reason": f"hermes-response-gate: offering {settings.expertise_label} help ({options_source}, {len(options)} options)",
        }

    async def _cancel_open_prompt(gateway: Any, source: Any, key: str, *, notice: str = "Dismissed") -> int:
        clarify_id = state.prompt_id(key)
        was_pending = state.prompt_pending_remaining(key) > 0
        dropped = state.take_pending_messages(key)
        if clarify_id:
            try:
                from approval import clarify_gateway as clarify_mod

                clarify_mod.resolve_gateway_clarify(clarify_id, clarify_mod.CANCELLED)
            except Exception as exc:  # noqa: BLE001 - never fatal
                logger.warning("hermes-response-gate: prompt cancel failed (%s)", exc)
            adapter = _adapter_for(gateway, source)
            retire = getattr(type(adapter), "retire_clarify_card", None) if adapter is not None else None
            if callable(retire):
                try:
                    await retire(adapter, clarify_id, notice)
                except Exception:  # noqa: BLE001 - best-effort card retirement
                    pass
        if was_pending or clarify_id:
            state.note_prompt_cleared(key)
        return len(dropped)

    async def pre_gateway_dispatch(event=None, gateway=None, session_store=None, **_kwargs):  # noqa: ANN001
        del session_store, _kwargs
        if settings.mode not in ("chime", "on", "all") or event is None:
            return None
        source = getattr(event, "source", None)
        if source is None or getattr(event, "internal", False):
            return None
        if getattr(source, "is_bot", False):
            return None
        if getattr(event, "prompt_response", None):
            return None  # a structured reply (approval / choice card tap) is never gated
        platform = _platform_name(getattr(source, "platform", ""))
        chat_id = str(getattr(source, "chat_id", "") or "")
        if not settings.platform_gated(platform) or not settings.chat_gated(chat_id):
            return None
        text = _as_text(getattr(event, "text", ""))
        if not text.strip() or _bypassed(text):
            return None

        raw_thread_id = str(getattr(source, "thread_id", "") or "")
        message_id = str(getattr(event, "message_id", "") or "")
        is_threaded = bool(raw_thread_id and raw_thread_id != message_id)
        key = thread_key(platform, chat_id, raw_thread_id if is_threaded else "")

        if _is_for_me(event, settings):
            dropped_count = await _cancel_open_prompt(gateway, source, key, notice="Cancelled")
            state.note_bot_activity(key)
            _note_root_activity(state, source, message_id)
            logger.info(
                "hermes-response-gate: mode=mention thread=%s -> normal dispatch (held dropped=%d)",
                key, dropped_count,
            )
            return None

        if state.prompt_pending_remaining(key) > 0:
            # One of our prompts is still answerable. Resolve it when this message IS the answer;
            # never hand prose to the gateway's pending-prompt intercept, which cancels the card.
            clarify_id = state.prompt_id(key)
            if " ".join(text.split()).casefold() in SKIP_WORDS:
                dropped_count = await _cancel_open_prompt(gateway, source, key, notice="Dismissed")
                logger.info(
                    "hermes-response-gate: skip word %r dismissed open prompt in thread=%s (held dropped=%d)",
                    text[:60], key, dropped_count,
                )
                return {"action": "skip", "reason": "hermes-response-gate: prompt dismissed by skip word"}
            if _DIRECTIVE_PATTERNS.search(text):
                trigger = state.entry(key).get("prompt_trigger")
                pending_question = next(
                    (msg for msg in reversed(state.pending_messages(key)) if "?" in msg),
                    trigger if isinstance(trigger, str) else "",
                )
                dropped_count = await _cancel_open_prompt(gateway, source, key, notice="Cancelled")
                if pending_question:
                    return await _decide_and_offer(
                        gateway=gateway, adapter=_adapter_for(gateway, source), event=event, source=source,
                        text=text, platform=platform, chat_id=chat_id, key=key, pending_question=pending_question,
                    )
                state.note_bot_activity(key)
                logger.info(
                    "hermes-response-gate: directive %r cancelled open prompt in thread=%s -> normal dispatch (held dropped=%d)",
                    text[:60], key, dropped_count,
                )
                return None
            outcome = ""
            if clarify_id:
                try:
                    from approval import clarify_gateway as clarify_mod

                    outcome = clarify_mod.attempt_text_response(clarify_id, text)
                except Exception as exc:  # noqa: BLE001 - never fatal
                    logger.warning("hermes-response-gate: typed-answer check failed (%s)", exc)
            if outcome == _TEXT_RESOLVED:
                logger.info("hermes-response-gate: typed answer resolved the open prompt in thread=%s", key)
                return {"action": "skip", "reason": "hermes-response-gate: prompt answered by text"}
            if outcome == _TEXT_REJECTED_SELECTION:
                logger.info(
                    "hermes-response-gate: %r is not one of the options; prompt stays open in thread=%s",
                    text[:60], key,
                )
                return {"action": "skip", "reason": "hermes-response-gate: invalid selection, prompt still open"}
            if outcome == _TEXT_NO_PENDING:
                dropped = state.take_pending_messages(key)
                state.note_prompt_cleared(key)
                logger.info(
                    "hermes-response-gate: stale prompt in thread=%s (no_pending) -> cleared (held dropped=%d)",
                    key, len(dropped),
                )
            else:
                adapter = _adapter_for(gateway, source)
                transcript, transcript_messages, _origin = await fetch_context(
                    adapter, event,
                    token=slack_token or "",
                    thread_limit=settings.recent_thread_messages,
                    channel_limit=settings.recent_channel_messages,
                    max_chars=settings.max_transcript_chars,
                )
                prose_decision = await asyncio.to_thread(
                    gate.evaluate, text,
                    platform=platform,
                    chat_id=chat_id,
                    thread_id=raw_thread_id,
                    user_id=str(getattr(source, "user_name", "") or getattr(source, "user_id", "") or ""),
                    chat_name=str(getattr(source, "chat_name", "") or ""),
                    transcript=transcript,
                    transcript_messages=transcript_messages,
                    prior_offers=state.offers(key),
                    prior_engaged=state.engaged(key),
                    seconds_since_offer=state.seconds_since_offer(key),
                    seconds_since_engaged=state.seconds_since_engaged(key),
                    seconds_since_bot_activity=state.seconds_since_bot_activity(key),
                    can_reply=True,
                    reply_to_is_own_message=bool(getattr(event, "reply_to_is_own_message", False)),
                    assistant_names=settings.bot_names,
                    addressed_phrases=settings.mention_patterns,
                    source="pending_prose",
                )
                is_addressed = prose_decision.decided_by == "model" and (
                    prose_decision.intent in ADDRESSED_INTENTS
                    or (prose_decision.engaging or 0.0) >= settings.engaging_threshold
                )
                if clarify_id and is_addressed:
                    try:
                        from approval import clarify_gateway as clarify_mod

                        if clarify_mod.mark_awaiting_text(clarify_id):
                            resolved = clarify_mod.attempt_text_response(clarify_id, text)
                            if resolved == _TEXT_RESOLVED:
                                logger.info(
                                    "hermes-response-gate: addressed prose resolved open prompt in thread=%s",
                                    key,
                                )
                                return {"action": "skip", "reason": "hermes-response-gate: prompt answered by addressed prose"}
                    except Exception as exc:  # noqa: BLE001 - never fatal
                        logger.warning("hermes-response-gate: addressed-prose resolve failed (%s)", exc)
                state.note_pending_message(key, text, message_id)
                logger.info(
                    "hermes-response-gate: prompt open in thread=%s (%.0fs left) -> message held, card stays answerable",
                    key, state.prompt_pending_remaining(key),
                )
                return {"action": "skip", "reason": "hermes-response-gate: prompt still open, message held"}

        state.note_seen(key)
        adapter = _adapter_for(gateway, source)
        return await _decide_and_offer(
            gateway=gateway, adapter=adapter, event=event, source=source, text=text,
            platform=platform, chat_id=chat_id, key=key,
        )

    ctx.register_hook("pre_gateway_dispatch", pre_gateway_dispatch)
    logger.info("hermes-response-gate: hook registered (pre_gateway_dispatch)")
