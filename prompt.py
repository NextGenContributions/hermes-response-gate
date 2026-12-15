"""Posting the choice prompt into a Slack thread and waiting for an answer.

The gateway's clarify machinery is reused — the same pending-entry registry, the same
``send_clarify`` card, the same text intercept for typed replies — but with **our own
timeout** instead of the global ``agent.clarify_timeout`` (90 s by default, which real
humans in a busy thread miss; the first live run's prompt expired while they were still
typing).

Everything here is blocking on purpose: call :func:`send_choice_prompt` from
``asyncio.to_thread``, never on the gateway loop.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Optional

logger = logging.getLogger("hermes_plugins.hermes_response_gate")

ANSWERED = "answered"
TIMED_OUT = "timed_out"
CANCELLED = "cancelled"
UNDELIVERED = "undelivered"

_SEND_ACK_WINDOW = 10.0


def _thread_metadata(runner: Any, source: Any) -> dict:
    getter = getattr(runner, "_thread_metadata_for_source", None)
    if callable(getter):
        try:
            return getter(source) or {}
        except Exception:  # noqa: BLE001 - metadata is cosmetic
            return {}
    return {}


def _post_text_fallback(loop: Any, adapter: Any, *, chat_id: str, question: str,
                        choices: list[str]) -> bool:
    """Plain-text version of the prompt, for adapters (or failures) without a card."""
    lines = [question, ""]
    lines += [f"{index}) {choice}" for index, choice in enumerate(choices, 1)]
    lines += ["", "Reply with the number or the option text. (Type \"skip\" to ignore.)"]
    async def _send():
        return await adapter.send(chat_id=chat_id, text="\n".join(lines))
    try:
        asyncio.run_coroutine_threadsafe(_send(), loop).result(timeout=_SEND_ACK_WINDOW)
        return True
    except Exception as exc:  # noqa: BLE001 - the caller decides what a failed prompt means
        logger.warning("hermes-response-gate: plain-text prompt failed: %s", exc)
        return False


def _retire(loop: Any, adapter: Any, clarify_id: str) -> None:
    """Stop a pending card from looking answerable once the wait is over."""
    retire = getattr(type(adapter), "retire_clarify_card", None)
    if not callable(retire):
        return
    try:
        from gateway.run_turn_runner import _clarify_expired_notice

        notice = _clarify_expired_notice()
    except Exception:  # noqa: BLE001 - notice text is cosmetic
        notice = "This prompt expired."
    try:
        asyncio.run_coroutine_threadsafe(retire(adapter, clarify_id, notice), loop)
    except Exception:  # noqa: BLE001 - card retirement is best-effort
        pass


def _retire_answered(loop: Any, adapter: Any, clarify_id: str, answer: str) -> None:
    """Mark the card answered once a typed reply resolved it (a tap updates itself)."""
    retire = getattr(type(adapter), "retire_clarify_card", None)
    if not callable(retire):
        return
    try:
        from agent.i18n import t

        notice = t("gateway.clarify.answered", response=answer)
    except Exception:  # noqa: BLE001 - notice text is cosmetic
        notice = f"Answered: {answer}"
    try:
        asyncio.run_coroutine_threadsafe(retire(adapter, clarify_id, notice), loop)
    except Exception:  # noqa: BLE001 - best-effort
        pass


def send_choice_prompt(
    runner: Any,
    adapter: Any,
    source: Any,
    loop: Any,
    *,
    question: str,
    choices: list[str],
    session_key: str,
    timeout: float = 300.0,
    on_open: Optional[Any] = None,
) -> tuple[Optional[str], str]:
    """Post the prompt and wait up to ``timeout`` seconds. ``(answer_or_None, outcome)``.

    Outcome is ``answered`` / ``timed_out`` / ``cancelled`` / ``undelivered``. The pending
    entry is always cleared, so a late click cannot resolve a dead prompt.
    """
    from approval import clarify_gateway
    from approval.context import prompt_authority

    clarify_id = uuid.uuid4().hex[:10]
    authority = prompt_authority(
        str(getattr(source, "user_id", "") or ""),
        str(getattr(source, "user_name", "") or ""),
        str(getattr(source, "chat_type", "") or ""),
    )
    clarify_gateway.register(clarify_id, session_key, question, list(choices), authority=authority)
    if callable(on_open):
        on_open(clarify_id)  # the caller stores it: typed answers must find this prompt
    chat_id = str(getattr(source, "chat_id", "") or "")
    send_kwargs = dict(
        chat_id=chat_id, question=question, choices=list(choices), clarify_id=clarify_id,
        session_key=session_key, metadata=_thread_metadata(runner, source),
    )
    try:
        card = asyncio.run_coroutine_threadsafe(adapter.send_clarify(**send_kwargs), loop)
        outcome = "ambiguous"
        try:
            from gateway.run import _approval_send_outcome

            outcome = _approval_send_outcome(card, timeout=_SEND_ACK_WINDOW)
        except Exception:  # noqa: BLE001 - fall back to a plain result() probe
            try:
                card.result(timeout=_SEND_ACK_WINDOW)
                outcome = "sent"
            except Exception as exc:  # noqa: BLE001
                logger.warning("hermes-response-gate: clarify card send failed: %s", exc)
                outcome = "failed"
        delivered = outcome in ("sent", "ambiguous")
        if outcome == "declined":
            logger.warning("hermes-response-gate: the connector declined the clarify card; not re-sending as text")
            clarify_gateway.clear_session(session_key)
            return None, UNDELIVERED
        if not delivered:
            logger.warning("hermes-response-gate: clarify card not delivered (%s); trying a plain-text prompt", outcome)
            if not _post_text_fallback(loop, adapter, chat_id=chat_id, question=question, choices=choices):
                clarify_gateway.clear_session(session_key)
                return None, UNDELIVERED

        response = clarify_gateway.wait_for_response(clarify_id, timeout=float(timeout))
        if response == clarify_gateway.CANCELLED:
            return None, CANCELLED
        if response == clarify_gateway.SKIPPED:
            _retire_answered(loop, adapter, clarify_id, "skipped")
            return None, CANCELLED
        if response is None or response == "":
            _retire(loop, adapter, clarify_id)
            return None, TIMED_OUT
        _retire_answered(loop, adapter, clarify_id, str(response))
        return str(response), ANSWERED
    finally:
        # Never leave a stale entry behind: a click after the deadline must not resolve.
        try:
            clarify_gateway.clear_session(session_key)
        except Exception:  # noqa: BLE001 - best effort
            pass
