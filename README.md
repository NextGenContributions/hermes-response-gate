# hermes-response-gate — a thread-aware Finance chime-in gate for Hermes

Every message in a configured chat is judged **in the context of its recent conversation**
by an OpenRouter **Decisions** model (`typesafe/jev-1.14`): does the hardcoded expertise
(prototype: **Finance**) fit what is being discussed, and is it worth speaking up now?

- **Worth it (`prompt`)** → the assistant has not been engaged in this thread recently:
  options are **drafted for this conversation** by a chat model and posted as a choice
  prompt. Someone picks one → the agent does exactly that, grounded in the conversation.
  Nobody answers before the prompt expires → the thread sees nothing, and the next message
  is evaluated normally.
- **Worth it (`reply`)** → the assistant recently posted a prompt and users engaged within
  `reply_window_seconds` (1800 s): the agent wakes and replies **directly in-thread**, no
  options list.
- **Not worth it (`silent`)** → users talking amongst themselves, off-topic, or small talk:
  the message is dropped at gateway ingress: no agent turn, no tokens, no reply.

**Every message is decided.** v2 muted the gate with a per-thread cooldown after an offer;
a missed prompt therefore silenced 15 minutes of a very finance-y conversation (see
*What broke in the first live run*). Time-based muting of decisions is gone.

## How a message flows

```mermaid
flowchart TD
    A[Slack message in a configured channel] --> B{pre_gateway_dispatch}
    B -->|scope / slash / prompt pending| A2[normal dispatch]
    B --> C[fetch recent conversation:<br/>thread replies + channel messages]
    C --> D{Jev: expertise_fit + chime_in}
    D -->|no| E[skip: no turn, no reply]
    D -->|yes| F[deepseek drafts 4 options for this conversation]
    F --> G[post choice prompt into the thread]
    G --> G2{message while prompt is open?}
    G2 -->|it is an answer| I[wake the agent with the choice + conversation]
    G2 -->|anything else| H2[hold the message; card stays answerable]
    G -->|nobody answers in prompt_timeout| H[card retired — silence]
    H --> H3[replay the newest held message through the gate]
    I --> J[agent does the work, replies in the thread]
```

One hook, one decision model, one prompt. The gate never answers the trigger message
itself — the agent only starts once a human (or bot) has picked an option.

## What broke in the second live run (fixed in 4.0.0)

| Symptom | Cause | Fix |
|---|---|---|
| A normal message written while the prompt was up made the prompt disappear | `pre_gateway_dispatch` passed prose through to the gateway's pending-prompt intercept, which treats unmatched prose as "the user moved on" and **cancels the card** (`gateway/run_inbound.py`: `TEXT_REJECTED_PROSE` → `_release_pending_clarify`) | the plugin now owns the pending window: an answer-shaped message resolves the prompt (`clarify_gateway.attempt_text_response`); anything else is **held** and the card stays answerable for its full 300 s |
| After answering one prompt, the next finance question got no prompt | `engaged_cooldown_seconds` suppressed the offer for 5 minutes after any answered prompt | removed. Every message is decided **and** offered; only a prompt that is still open suppresses a second one |
| Options were hardcoded | — | `deepseek/deepseek-v4.1-flash-1017` (OpenRouter) drafts 4 options per prompt from the recent conversation; the static list is only the fallback |

## What broke in the first live run (fixed in 3.0.0)

| Symptom | Cause (from `logs/gateway.log`) | Fix |
|---|---|---|
| First prompt worked, then a prompt expired while people were still typing | the prompt used the global `agent.clarify_timeout` — **90 s** | `prompt_timeout_seconds: 300`, owned by the plugin (own wait loop over the same clarify registry) |
| After the missed prompt, "no more messages are being checked" | `skip thread=… reason=cooldown (last offer 216s ago, cooldown 900s)` — every later message was dropped **without a decision call** for 15 min | decisions are never time-muted; only the *offer* waits, and only after an **answered** offer (`engaged_cooldown_seconds: 300`) |
| The decision had no conversation to judge | `CHIME-IN … transcript=0`: the adapter's cached thread helper returned nothing and the plugin swallowed the failure | fetch from the Slack Web API directly (`conversations.replies` + `conversations.history`), merge/dedupe, and log `context=Nmsgs(slack_api)` or the failure reason |
| "We talk about finances, no response" | state recorded an offer even when the prompt expired; combined with the cooldown above, the thread went quiet | `missed` and `engaged` are counted separately; a miss clears the pending window and nothing else |

## The decision call

`POST https://openrouter.ai/api/alpha/decisions`, model `typesafe/jev-1.14`, two typed
questions plus a topic class:

```json
{
  "model": "typesafe/jev-1.14",
  "state": {
    "expertise": "Finance",
    "latest_message": "gross margin is 71% but runway is 14 months — raise a bridge now?",
    "latest_author": "Alex",
    "chat": "test-channel",
    "thread_transcript": "- 14:02 U0EXAMPLE02 (human): lets talk about our company finance …\n- 14:02 U0EXAMPLE01 (human): no clue how atm",
    "prior_offers_by_assistant": 0
  },
  "questions": {
    "expertise_fit": {"type": "noul", "instructions": "…calibrated: 0.8-1.0 substantively finance, 0.4-0.6 superficial, 0.0-0.2 other…"},
    "chime_in":      {"type": "noul", "instructions": "…0.8-1.0 substantive unanswered finance claim/number/plan; 0.0-0.2 small talk, off-topic, already answered…"},
    "topic":         {"type": "choice", "criteria": {"markets": "…", "valuation": "…", "cash_flow": "…", "funding": "…", "small_talk": "…", "other_topic": "…"}}
  }
}
```

Chime when **both** probabilities clear their own bar
(`chime_in >= threshold` **and** `expertise_fit >= fit_threshold`, default 0.5 each).
Two questions, because they fail differently: `expertise_fit` reads the conversation,
`chime_in` is the "is this message worth a reply right now" judgement. Explicit
calibration anchors in the instructions matter — with them, finance messages land at
`chime 0.81-0.91` and off-topic/small talk at `0.08-0.18`:

| Message (with a finance-flavoured conversation attached) | fit | chime | topic |
|---|---|---|---|
| "So can we actually reach 10M ARR by tomorrow?" | 0.59 | 0.81 | budgeting |
| "gross margin is 71% but runway is 14 months — raise a bridge now?" | 0.61 | 0.88 | funding |
| "ok serious: what would you do to 10x revenue?" | 0.71 | 0.91 | budgeting |
| "the CI runner timed out" | 0.44 | 0.16 | other_topic |
| "thanks all, talk tomorrow" | 0.51 | 0.18 | small_talk |

≈$0.000035 and 180–400 ms per decision. `typesafe/jev-1.14` rejects
`/api/v1/chat/completions` ("is a decisions model"); the endpoint above is the only one
that serves it.

## The choice prompt

The plugin posts the prompt itself — the gateway's own clarify card (buttons on Slack, a
numbered list + typed reply elsewhere), but with its own timeout:

Options are drafted per prompt by `deepseek/deepseek-v4.1-flash-1017` (OpenRouter chat
completions, `max_tokens` 2000 because its reasoning tokens count against the budget),
given the recent conversation and the trigger message. Real output for the 10M-ARR
conversation:

```
Check current ARR run rate · Research $10M ARR benchmarks · Give view on $10M feasibility · Draft ARR gap memo
```

Rules in the drafting prompt: 2–6 words, verb first, name the metric/company/artefact
where possible, mix checking a claim, research, a view and an artefact, no generic filler.
The platform adds its own free-text "Other" row. If the draft call fails, returns
unusable JSON or fewer than two options, the configured `chime_options` list is used and
the log says `options=fallback:<reason>` — a prompt is never blocked by this step.

Clicking (or typing) an option wakes the agent in that thread; it then does exactly that,
grounded in the conversation.

`prompt_timeout_seconds` (default **300 s**) — the global `agent.clarify_timeout` is only
90 s, and humans in a busy thread miss that. No answer → the card is retired, no wake, no
cooldown. Answer → `gateway.wake.deliver_wake()` starts a turn in the same thread with the
chosen option and the conversation so far. Typing "skip"/"no"/"later" counts as declining.

While a prompt is pending, every message in that thread passes through untouched (one of
them may be the answer being typed), and the pending window is cleared the moment the
prompt resolves.

## Files

| File | What it is |
|---|---|
| `plugin.yaml` | manifest: name, hook, `config_schema` for the settings below |
| `__init__.py` | `register(ctx)`: the `pre_gateway_dispatch` hook, scope checks, `offer_choice`, `build_work_directive`, `map_choice` |
| `gate.py` | decision engine: request build, HTTP, answer parsing, JSONL log |
| `options.py` | drafts the prompt's options with `deepseek/deepseek-v4.1-flash-1017`, with a fallback to the configured list |
| `prompt.py` | posts the choice prompt (clarify registry + card) with its own timeout; text fallback; retires expired cards |
| `threads.py` | recent-conversation fetch (Slack Web API, thread + channel) and per-thread state |
| `cli.py` | ask the gate from a shell: `python3 cli.py "…"` / `--transcript-file thread.txt` |
| `tests/test_gate.py` | 73+ unit tests (`python3 -m unittest discover -s tests`) |
| `~/.hermes/workspace/hermes-response-gate/harness.py` | end-to-end harness: real `MessageEvent`/`SessionSource`, stubbed Slack HTTP + prompt + wake |

## Settings

`~/.hermes/config.yaml` → `plugins.entries.hermes-response-gate.settings`. Write with
`hermes config set --force plugins.entries.hermes-response-gate.settings.<key> <value>`, then
`hermes plugins disable/enable hermes-response-gate` to reload the running gateway.

| Setting | Value | Meaning |
|---|---|---|
| `mode` | `chime` | `off` = behave exactly as if the plugin were not installed |
| `decision_model` | `typesafe/jev-1.14` | the setting is **not** called `model` — that name is reserved |
| `base_url` | `https://openrouter.ai` | decisions path is appended |
| `api_key_env` | `OPENROUTER_API_KEY` | gateway env, else `~/.hermes/.env` |
| `slack_token_env` | `SLACK_BOT_TOKEN` | bot token used to read the conversation (gateway env, else `~/.hermes/.env`) |
| `platforms` | `["slack"]` | platforms the gate applies to |
| `chat_ids` | `["C0EXAMPLE0"]` | test-channel only; empty would mean every chat |
| `expertise` | `Finance` | the hardcoded expertise the model weighs the conversation against |
| `chime_question` | `Finance looks relevant in this thread — what would be most useful?` | the prompt's question |
| `threshold` / `fit_threshold` / `engaging_threshold` / `reply_threshold` | `0.5` each | chime_in / expertise_fit / engaging / direct_reply bars |
| `reply_window_seconds` | `1800` | window after engagement where `mode=reply` is allowed |
| `reply_min_gap_seconds` | `10` | minimum seconds between direct replies in the same thread (`suppressed=burst-gap` inside the gap) |
| `bot_names` / `bot_user_id` | `["athena"]` / `""` | whole-word names or Slack user id that bypass the gate (`mode=mention`) |
| `enable_reactions` / `reaction_emoji` | `true` / `eyes` | fire-and-forget reaction added when engaging (`prompt` or `reply`) |
| `prompt_timeout_seconds` | `300` | how long the prompt stays answerable (a non-answer message is held, not a dismissal) |
| `options_model` | `deepseek/deepseek-v4.1-flash-1017` | chat model that drafts the options |
| `options_count` / `options_max_tokens` / `options_timeout_seconds` | `4` / `2000` / `20` | how many options, the drafter's token budget, its HTTP timeout |
| `chime_options` | 4 static strings | **fallback** only, used when the drafter fails |
| `recent_thread_messages` | `30` | thread replies fetched for context |
| `recent_channel_messages` | `30` | recent channel messages fetched alongside |
| `max_transcript_chars` | `6000` | conversation size handed to the model and the agent |
| `fail_mode` | `open` | model error → leave the message alone; `closed` → stay silent |
| `bypass_prefixes` | `["/"]` | slash commands always pass (`/help`, `/new`, `/restart`) |
| `timeout_seconds` | `10` | per decision call |
| `log_path` / `state_path` | *(unset)* | `~/.hermes/logs/hermes-response-gate.jsonl` / `plugins/hermes-response-gate/thread-state.json` |

Also bypassed: internal events, structured prompt/approval replies, empty text, and chats
outside `chat_ids`. While a prompt is pending, messages are held by the plugin (resolved if
they are an answer) rather than passed to the gateway.

## Turn it off

```bash
hermes config set --force plugins.entries.hermes-response-gate.settings.mode off   # instant, code-level
hermes plugins disable hermes-response-gate                                        # unloads the hook (reload)
```

## Evidence

```bash
tail -f ~/.hermes/logs/hermes-response-gate.jsonl    # one line per decision, mode=silent|prompt|reply
grep hermes-response-gate ~/.hermes/logs/gateway.log  # registration, mode=silent / mode=prompt / mode=reply, choice picked
cat ~/.hermes/plugins/hermes-response-gate/thread-state.json   # offers / engaged / direct_replies / missed / prompt pending
```

Gateway log shapes:
- `hermes-response-gate: mode=mention thread=… -> normal dispatch (held dropped=0)` (direct mention/name bypass; cancels and retires any open prompt, records `last_bot_activity`)
- `hermes-response-gate: chain=gate mode=… fit=… engaging=… chime=… reply=… intent=… topic=…`
- `hermes-response-gate: chain=tiebreak step_in=… decision=engage|skip` (rescue-only when gate verdict is `silent`, `chime >= 0.35`, and `max(fit, engaging) >= 0.35`)
- `hermes-response-gate: chain=style full|brief|clarify` (at wake time; `fallback` defaults to `full`)
- `hermes-response-gate: mode=silent thread=… fit=… chime=… reply=… topic=… context=Nmsgs(slack_api)`
- `hermes-response-gate: mode=prompt thread=… fit=… chime=… reply=… [clipped=no_recent_engagement] -> options=model …`
- `hermes-response-gate: mode=reply thread=… fit=… engaging=… chime=… reply=… intent=… topic=… -> direct wake` (or `mode=reply suppressed=burst-gap` within `reply_min_gap_seconds`)
- `hermes-response-gate: reactions disabled for 1h: Slack rejected reactions.add for this bot (missing the \`reactions:write\` scope). Add it at https://api.slack.com/apps → OAuth & Permissions → Bot Token Scopes, then reinstall the app.` (logged once per hour when `reactions.add` fails)

**Decision chain & reactions:**
1. **Mention bypass**: `_is_for_me` matches `<@bot_user_id>`, `mention_patterns` (`"hey athena"`, `"athena,"`), or `event.reply_expected is True`, cancels/retires any open prompt, records `last_bot_activity`, and returns `None`. Loose name-drops (`bot_names`) go through the gate.
2. **Gate call**: `expertise_fit`, `engaging`, `chime_in`, `direct_reply`, `intent`, `topic`.
   - `intent` classes: `addresses_bot`, `follow_up_to_bot`, `directive_to_bot` (all three in `ADDRESSED_INTENTS`), `finance_question`, `peer_chat`, `small_talk`, `other`.
   - `addressed = intent == "directive_to_bot" or (engaging >= engaging_threshold and intent in ADDRESSED_INTENTS)` (plus `_DIRECTIVE_PATTERNS` deterministic safety net for phrases like `"just answer"`, `"no options"`, `"just tell me"`).
   - `finance_ask = intent == "finance_question" and chime >= threshold`
   - `engage = addressed or finance_ask or (chime >= threshold and fit >= fit_threshold)`
   - `mode = silent` if `not engage`; `reply` if `addressed or (direct_reply >= reply_threshold and can_reply)`; `prompt` otherwise.
   - Requiring `intent` stops bare acknowledgements (`engaging=0.65`, `small_talk`/`peer_chat`) from engaging while answering direct questions and directives to the bot regardless of `chime_in`; `finance_ask` rescues clear finance questions when channel noise dilutes `fit`. Slack's adapter does not set `reply_to_is_own_message` (kept for platforms that do), so `seconds_since_last_bot_activity` and `assistant_recently_engaged` are passed in `state`.
3. **Tie-break call** (borderline rescue only): single `step_in` `noul` call only when the gate verdict is `silent` and either `chime_in >= 0.35 and max(fit, engaging) >= 0.35` or `chime_in >= 0.5 and intent == "finance_question"`. It can only raise `engaging` (`max(engaging, step_in)`), never veto an existing engage.
4. **Reaction**: on `prompt` or `reply`, fires `_add_reaction` asynchronously with `reaction_emoji` (default `eyes`), including on replayed held messages. Requires the `reactions:write` Slack bot token scope; on `missing_scope` / failure, logs one actionable warning and skips reaction attempts for 1 hour (auto-resets on success).
5. **Style call** (wake time): `style` (`full` | `brief` | `clarify`) is injected into the wake directive, and the JSONL row is written once `style` is known.

| `addressed` (`directive_to_bot` or `engaging >= thr` & `intent` in `ADDRESSED_INTENTS`) | `finance_ask` (`intent == finance_question` & `chime >= thr`) | `chime >= thr` & `fit >= thr` | `direct_reply >= thr` & `can_reply` | Mode |
|---|---|---|---|---|
| Yes | Any | Any | Any | `reply` |
| No | Yes | Any | Yes | `reply` |
| No | Yes | Any | No | `prompt` |
| No | No | Yes | Yes | `reply` |
| No | No | Yes | No | `prompt` |
| No | No | No | Any | `silent` |

**Pending-prompt handling (while a choice card is open):**

| Inbound message | Action |
|---|---|
| Skip word (`skip`, `no`, `later`, …) | Cancel & retire card, drop held messages (`skip`) |
| Directive phrase (`just answer`, `no options`, `just tell me`, …) | Cancel & retire card, record `last_bot_activity`, normal dispatch (`None`) |
| Option number, exact label, or text after tapping **Other** (`resolved`) | Resolve open prompt with that text (`skip`; `offer_choice` wakes agent) |
| Invalid numeric selection (`rejected_selection`) | Keep prompt open (`skip`) |
| Stale prompt (`no_pending`) | Clear pending window and evaluate normally |
| Prose aimed at bot (`intent` in `ADDRESSED_INTENTS` or `engaging >= thr`) | `mark_awaiting_text` + resolve open prompt with typed text (`skip`; wakes agent with typed choice) |
| Peer chatter / unrelated prose | Hold message (with `message_id`) and replay newest on timeout |

**State keying (top-level vs. thread):** Slack sets `source.thread_id == event.message_id` on top-level channel messages when `reply_in_thread=true`. The gate keys genuine thread replies on `slack:<chat>:<thread_id>` and top-level channel messages on `slack:<chat>:-` so top-level messages share channel engagement state while `fetch_context` still uses `source.thread_id`.

A decision line carries `mode`, `chime`, `fit`, `engaging`, `engaging_threshold`, `chime_probability`, `direct_reply_probability`,
`intent`, `tiebreak`, `style`, `can_reply`, `reply_clipped`, `prior_engaged`, `seconds_since_engaged`, `topic`,
`transcript_messages`, `prior_offers`, `decided_by` (`model` / `fail_open` /
`fail_closed`), `latency_ms`, `cost`, `decision_id` and the truncated message. Every
decision log line carries `context=Nmsgs(slack_api)` so an empty conversation is
visible at a glance.

## Mistakes we made (so the next person doesn't)

- **Prose cancels a gateway clarify prompt.** `pre_gateway_dispatch` runs before the
  pending-prompt intercept; passing a normal message through while your card is open makes
  `gateway/run_inbound.py` treat it as "the user moved on" (`TEXT_REJECTED_PROSE` →
  `_release_pending_clarify`) and the card dies. Own the window: resolve answer-shaped
  text yourself with `clarify_gateway.attempt_text_response`, hold everything else, and
  replay it when the prompt ends.
- **An answered offer must not mute the next one.** A "don't nag" cooldown measured from
  the last *answered* prompt reads to users as "it stopped working" the moment they ask
  the next question 20 seconds later. A prompt that is still open already prevents
  duplicates; that is the only suppression needed.

- **A cooldown that suppresses *decisions* is a bug, not a safeguard.** "Don't nag" must
  only hold back the *offer*, and only after a real engagement — otherwise one missed
  prompt turns the bot deaf for 15 minutes.
- **A timeout on the prompt is a mute button people press by accident.** 90 s is too short
  for humans mid-conversation; own the prompt lifetime (300 s here) instead of inheriting
  `agent.clarify_timeout`.
- **Do not trust an adapter's private history helper without logging it.** The v2 fetch
  returned zero messages and swallowed the exception; the model then judged a single
  orphan line. Fetch from the platform API directly and log `count + origin` (or the
  failure) on every decision.
- **A rewritten message asking the model to "call clarify first" is not a contract.** Run
  through a real turn it answered the question directly (13 tool calls, no prompt).
  Determinism belongs in the plugin: post the card, wake the agent only after a choice.
- **`ctx.ask_choice` returns None inside a hook.** It needs an asker bound by a
  slash-command dispatcher (`hermes_cli/plugin_choices.py`). Use the clarify registry +
  `adapter.send_clarify` (`prompt.py`) instead.
- **The prompt's answer arrives as an ordinary message.** `pre_gateway_dispatch` runs
  before the pending-reply intercepts, so a typed answer would be gated and swallowed.
  Track the pending prompt and pass messages through while it is open.
- **Never fail into a chime.** A decision-model outage must not start posting prompts: on
  error the hook leaves the message alone (`fail_mode: open`) instead of "chime".
- **`model` is a reserved plugin-settings key.** `ctx.get_config("model")` raises
  `Expected a plugin-relative config key…` and the whole plugin fails to load — it is
  `decision_model` here (`hermes_cli/plugins_state.py::_PLUGIN_SETTING_RESERVED_ROOTS`).
- **Decision models don't answer chat completions.** `/api/v1/chat/completions` returns
  HTTP 400 "is a decisions model and cannot be used with the chat/completions endpoint".
- **Plugin logs need the `hermes_plugins` prefix.** `gateway.log` filters by
  `hermes_logging.COMPONENT_PREFIXES`; `plugins.hermes-response-gate` writes into the void.
- **A skipped message needs `skip`, not `[SILENT]`.** Blocking a turn with `[SILENT]`
  depends on the chat's `allow_silence`; `pre_gateway_dispatch` `skip` does not and costs
  no turn.

## References

- Hermes hooks (`pre_gateway_dispatch`, `pre_llm_call`, return shapes):
  https://hermes-agent.nousresearch.com/docs/user-guide/features/hooks
- Hermes plugins (`register(ctx)`, `ctx.register_hook`, `config_schema`):
  https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins
- OpenRouter Decisions API: https://openrouter.ai/docs/guides/features/decisions
- TypeSafe Jev 1.14: https://openrouter.ai/typesafe/jev-1.14
- Decisions API condensed reference:
  https://github.com/OpenRouterTeam/skills/blob/main/skills/openrouter-decisions/references/decisions-api.md
- Slack Web API: `conversations.replies`, `conversations.history`
  https://api.slack.com/methods/conversations.replies
