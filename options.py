"""Draft the choice-prompt options with a regular chat model.

The static list ("Fact check this claim" and friends) is only a fallback now: given the
recent conversation and the trigger message, a chat model writes four short, concrete
actions the thread could ask the assistant to take *right now*.

Model: configured via ``options_model`` (for example ``deepseek/deepseek-v4.1-flash-1017``)
through the same OpenRouter key as the decision model (its reasoning tokens count
against ``max_tokens``, so the budget is generous). Any failure — timeout, bad JSON,
fewer than two usable options — falls back to the configured list and says so in the
log; a prompt is never blocked by this step.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

DEFAULT_OPTIONS_MODEL = "deepseek/deepseek-v4.1-flash-1017"
MAX_OPTION_CHARS = 60
MIN_OPTIONS = 2

_SYSTEM = (
    "You write the option list for a one-click offer in a Slack thread. {domain_sentence} "
    "Given the recent conversation and the newest message, write "
    "exactly {count} short actions the people in the thread could ask the assistant to take "
    "right now. Rules: 2-6 words each, verb first, concrete and specific to this conversation "
    "(name the number, company, metric or artefact involved where you can); mix checking a "
    "claim or number, researching, giving a view, and drafting an artefact; no numbering, no "
    "quotes, no trailing period, no option that would fit any conversation. Reply with JSON "
    "only: {{\"options\": [\"...\", \"...\", \"...\", \"...\"]}}"
)

_USER = "Recent conversation (oldest → newest):\n{conversation}\n\nNewest message: {trigger}"

_LEAD = re.compile(r"^[\s\-\*\u2022\u00b7\d\)\.]+")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def clean_option(value: Any) -> str:
    """One option as it should appear on a button."""
    text = " ".join(str(value or "").split())
    text = _FENCE.sub("", text)
    text = _LEAD.sub("", text).strip()
    text = text.strip(" \"'`.,;:—-")
    if len(text) > MAX_OPTION_CHARS:
        text = text[: MAX_OPTION_CHARS - 1].rstrip() + "…"
    return text


def parse_options(content: Any, *, count: int = 4, max_chars: int = MAX_OPTION_CHARS) -> list[str]:
    """Pull a de-duplicated option list out of a model reply; ``[]`` when it is unusable."""
    if isinstance(content, str):
        raw = _FENCE.sub("", content).strip()
        candidates: Any = None
        try:
            candidates = json.loads(raw)
        except ValueError:
            match = re.search(r"(\{.*\}|\[.*\])", raw, re.DOTALL)
            if match:
                try:
                    candidates = json.loads(match.group(1))
                except ValueError:
                    candidates = None
        if candidates is None:  # last resort: one option per line
            candidates = [line for line in raw.splitlines() if line.strip()]
        content = candidates
    if isinstance(content, dict):
        content = content.get("options") or content.get("choices") or content.get("items") or []
    if not isinstance(content, list):
        return []
    options: list[str] = []
    seen: set[str] = set()
    for item in content:
        option = clean_option(item)
        if not option or len(option) > max_chars:
            continue
        key = option.casefold()
        if key in seen or key in ("other", "others", "none"):
            continue
        seen.add(key)
        options.append(option)
        if len(options) >= count:
            break
    return options


def fallback_options(configured: list[str], count: int) -> list[str]:
    """The configured list, cleaned and capped — used when the model cannot deliver."""
    options: list[str] = []
    seen: set[str] = set()
    for item in configured or []:
        option = clean_option(item)
        if option and option.casefold() not in seen:
            seen.add(option.casefold())
            options.append(option)
        if len(options) >= count:
            break
    return options


def post_chat(url: str, body: dict[str, Any], api_key: str, timeout: float) -> dict[str, Any]:
    """POST a chat-completions body; raises on transport/HTTP errors."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "hermes hermes-response-gate options",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https endpoint from config
        return json.loads(response.read().decode("utf-8", "replace"))


def draft_options(
    *,
    conversation: str,
    trigger: str,
    expertises: Optional[list[str]] = None,
    model: str = DEFAULT_OPTIONS_MODEL,
    base_url: str = "https://openrouter.ai",
    api_key: str = "",
    count: int = 4,
    max_tokens: int = 2000,
    timeout: float = 20.0,
    fallback: Optional[list[str]] = None,
    poster: Callable[[str, dict[str, Any], str, float], dict[str, Any]] = post_chat,
) -> tuple[list[str], str, Optional[float]]:
    """``(options, source, cost)`` — ``source`` says ``model`` or why the fallback was used."""
    configured = list(fallback or [])
    if count <= 0:
        return configured, "config", None
    if not api_key:
        return fallback_options(configured, count), "fallback:no-key", None
    areas = [str(item).strip() for item in (expertises or []) if str(item).strip()]
    domain_sentence = (
        f"The assistant's configured areas are: {', '.join(areas)}."
        if areas
        else "The assistant is a generalist with no domain restriction."
    )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM.format(domain_sentence=domain_sentence, count=count)},
            {"role": "user", "content": _USER.format(conversation=conversation or "(no history)", trigger=trigger)},
        ],
        "temperature": 0.3,
        "max_tokens": max_tokens,
    }
    try:
        payload = poster(base_url.rstrip("/") + "/api/v1/chat/completions", body, api_key, timeout)
        message = ((payload.get("choices") or [{}])[0] or {}).get("message") or {}
        parsed = parse_options(message.get("content"), count=count)
        if len(parsed) < MIN_OPTIONS:
            return fallback_options(configured, count), "fallback:parse", None
        if len(parsed) < count:  # top up from the configured list rather than post fewer buttons
            for extra in fallback_options(configured, count * 2):
                if len(parsed) >= count:
                    break
                if extra.casefold() not in {option.casefold() for option in parsed}:
                    parsed.append(extra)
        usage = payload.get("usage") if isinstance(payload, dict) else None
        cost = float(usage["cost"]) if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)) else None
        return parsed[:count], "model", cost
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:200]
        except Exception:  # noqa: BLE001 - best-effort error text
            pass
        return fallback_options(configured, count), f"fallback:http-{exc.code}{detail and ':' + detail}", None
    except Exception as exc:  # noqa: BLE001 - a draft failure must never block the prompt
        return fallback_options(configured, count), f"fallback:{type(exc).__name__}", None
