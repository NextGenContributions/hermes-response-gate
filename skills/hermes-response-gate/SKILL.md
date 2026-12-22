---
name: hermes-response-gate
description: Use when configuring, installing, or troubleshooting the Hermes response gate — a thread-aware LLM decision gate in front of a Hermes gateway bot that picks silent, choice-card, or direct-reply per message. Covers install, settings, decision modes, and failure modes.
---

# Hermes response gate

`hermes-response-gate` is a **native Hermes plugin** (`plugin.yaml` + `register(ctx)`)
that gates every inbound message in configured chats with a Decisions model. For
each message it picks one mode:

- **`silent`** — peer chatter, small talk, or off-topic messages are dropped at
  gateway ingress (`{"action": "skip"}`): no agent turn, no tokens, no reply.
- **`prompt`** — the message is worth engaging on but the assistant has not been
  active in this thread recently: a chat model drafts context-specific options
  and posts them as a choice card (buttons on Slack). The agent wakes only if
  someone picks an option.
- **`reply`** — the message addresses the assistant, is a directive, or follows
  up inside an engaged thread: the agent wakes and answers directly, no card.

## Formats in this package

- **Hermes native plugin** (`plugin.yaml`, `__init__.py`, `gate.py`, …) — the live
  gate. This is what Hermes loads when both manifests are present.
- **Agent Plugins v1.0.0 portable package** (`plugin.json`, `skills/`,
  `mcp.json`) — the same repository root also conforms to the portable format so
  other Agent Plugins v1 clients can discover the bundled skill. Portable v1
  defines only skills and MCP servers; gateway hooks are not portable, so the
  live gate itself requires the native Hermes plugin. `mcp.json` is present with
  an empty server set because the gate ships no MCP server.

## Install (Hermes)

The repository is public — install directly (tracked git install, 24h auto-update on by default):

   ```bash
   hermes plugins install NextGenContributions/hermes-response-gate --enable
   # per profile: hermes --profile <name> plugins install NextGenContributions/hermes-response-gate --enable
   ```

1. Scope it in `config.yaml` under `plugins.entries.hermes-response-gate.settings`
   (use `hermes config set --force …`; never hand-edit config.yaml). At minimum:

   ```bash
   hermes config set --force plugins.entries.hermes-response-gate.settings.mode chime
   hermes config set --force plugins.entries.hermes-response-gate.settings.platforms '["slack"]'
   hermes config set --force plugins.entries.hermes-response-gate.settings.chat_ids '["<chat-id>"]'
   hermes config set --force plugins.entries.hermes-response-gate.settings.decision_model google/gemini-decision-2
   ```

2. Ensure the Decisions API key (e.g. `OPENROUTER_API_KEY`) and the platform bot
   token (e.g. `SLACK_BOT_TOKEN`) are in the gateway environment or
   `~/.hermes/.env`.
3. Hot-reload without a gateway restart:

   ```bash
   hermes plugins disable hermes-response-gate && hermes plugins enable hermes-response-gate
   ```

## How it decides

One Decisions API call per message asks for `expertise_fit`, `engaging`,
`chime_in`, and `direct_reply` (all `noul`) plus `intent` and `topic` choices,
judged against the recent thread transcript. Code then combines the scores:

- Directives (`directive_to_bot`) always engage and reply directly.
- Addressed messages (`addresses_bot`, `follow_up_to_bot`) reply directly.
- Question intents (`domain_question`, `finance_question`) prompt only when the
  assistant has **not** recently engaged in that thread; inside an engaged
  thread they are answered directly, whatever `direct_reply` scored.
- Everything else needs `chime_in` (and usually `expertise_fit`) above threshold,
  or it stays silent. A borderline tie-break call can rescue a silent verdict;
  it never vetoes an engage.
- Explicit bot mentions and "just answer me" style directives bypass the card
  entirely. A second, style call picks `full` / `brief` / `clarify` wording.

Engagement is recorded **before** the wake is delivered, on both the channel key
used for a top-level post and the thread key its replies use. Recording it only
after a successful wake loses the engaged state whenever the session is busy and
the wake is refused — follow-ups then wrongly sample as fresh chime-ins and get
choice cards mid-conversation. Refused wakes are retried with backoff.

## Settings that matter most

Full reference: the `config_schema` in `plugin.yaml` and the README settings
table. The ones that change behaviour:

- `mode` — `chime` (active) or `off` (behave as if uninstalled).
- `platforms` / `chat_ids` — scope; empty lists mean "every chat on the listed
  platforms" for `chat_ids`, so scope explicitly in shared workspaces.
- `expertises` — empty = unrestricted generalist; list = narrowed domains.
- `decision_model` — must be a Decisions-capable model (not `model`, which is a
  reserved settings root in Hermes).
- `reply_window_seconds` — how long an engaged thread stays in direct-reply mode.
- `reply_min_gap_seconds` — suppresses rapid double-text bursts of direct replies.
- `prompt_timeout_seconds` — how long a choice card stays answerable (default 300s).
- `fail_mode` — `open` (model error → normal dispatch) is the safe default;
  `closed` mutes the bot during an outage.

## Troubleshooting

- **Bot answers peer chat it should ignore**: check the decision log
  (`~/.hermes/logs/hermes-response-gate.jsonl`) for the row at that timestamp —
  `intent`, `engaging`, `fit`, `chime`, `direct_reply`, `can_reply` explain the
  verdict without re-deriving scores.
- **Choice card instead of an answer mid-conversation**: the thread was not in
  the engaged state at decision time. Check `can_reply` in the log row and the
  per-thread state file; engagement must be stamped before the wake, on the
  thread key. Questions in engaged threads must never prompt.
- **No reaction emoji on engaged messages**: the Slack app needs the
  `reactions:write` bot scope; without it the plugin logs one warning and backs
  off for an hour.
- **Gate seems deaf after a prompt expires**: there is no cooldown by design.
  Every in-scope message must reach the decision model; a muted thread means a
  prompt is still open (messages are held, then replayed) or `mode: off`.
- **Validate the package**: `hermes plugins validate <path>` runs the catalog
  checks; `hermes plugins doctor hermes-response-gate` confirms import and hook
  registration. Unit tests: `python3 -m unittest discover -s tests` in the
  plugin directory.
