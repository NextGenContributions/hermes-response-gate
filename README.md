# hermes-response-gate

A thread-aware chime-in gate for [Hermes](https://hermes-agent.nousresearch.com/).

Every inbound message in a configured chat is evaluated **in the context of its recent conversation** by a decision model served over the OpenAI-compatible Decisions API (for example, `typesafe/jev-1.14`):

- **Silent (`silent`)** — peer chatter, small talk, logistics, or off-topic messages are dropped at gateway ingress (`{"action": "skip"}`): no agent turn, no tokens, no reply.
- **Offer options (`prompt`)** — when a message is worth engaging on and the assistant has not been active in the thread recently, a chat model drafts 4 context-specific actions and posts them as a choice prompt (buttons on Slack). The agent wakes only if someone picks an option.
- **Direct reply (`reply`)** — when someone addresses the assistant directly, issues a directive (such as *"just tell me"*), or follows up within `reply_window_seconds` of an active engagement, the agent wakes and replies directly in-thread without posting an options card.

By default (`expertises: []`), the gate is **unrestricted**: it engages on any topic where a generalist assistant adds material value. You can optionally narrow it to a list of domains or topic codes (for example, `["Finance"]` or `["markets", "product", "hiring"]`).

Every message is evaluated independently—there is no time-based muting of decisions.

## How a message flows

```mermaid
flowchart TD
    A[Inbound message in configured platform / chat] --> B{pre_gateway_dispatch}
    B -->|off / outside scope / slash prefix| A2[normal dispatch]
    B -->|explicit mention or reply_expected| M[cancel open prompt & normal dispatch]
    B -->|prompt already open in thread| P{answer-shaped?}
    P -->|yes| I[resolve prompt & wake agent]
    P -->|skip word| X[cancel prompt & drop]
    P -->|other prose| H2[hold message; keep prompt open]
    B -->|no open prompt| C[fetch recent conversation:<br/>thread replies + channel messages]
    C --> D{Decision chain:<br/>gate + borderline tie-break}
    D -->|silent| E[skip: no turn, no reply]
    D -->|reply| S[style call -> wake agent for direct reply]
    D -->|prompt| F[options model drafts 4 actions]
    F --> G[post choice prompt into thread]
    G -->|option picked| S2[style call -> wake agent with choice]
    G -->|timeout| H[retire card & replay newest held message]
```

## Install and configure

This repository is public, so install it directly — no manual folder copy:

```bash
hermes plugins install NextGenContributions/hermes-response-gate --enable
```

For a specific profile, prefix with `--profile` (or use that profile's wrapper):

```bash
hermes --profile <name> plugins install NextGenContributions/hermes-response-gate --enable
```

`--enable` installs and enables in one step; the running gateway hot-reloads its plugin hooks. Installing this way creates a **tracked git install**: the gateway re-checks GitHub every 24h (`plugins.auto_update_check_hours`) and applies updates unattended (`plugins.auto_apply`, on by default) through the same security scan, loading new code in new sessions. Verify anytime:

```bash
hermes plugins check-updates          # want: class git at the latest SHA
hermes plugins doctor hermes-response-gate
```

1. Configure `~/.hermes/config.yaml` under `plugins.entries.hermes-response-gate.settings` (never hand-edit; use `hermes config set`, or the interactive `hermes plugins config hermes-response-gate`):

```bash
hermes config set --force plugins.entries.hermes-response-gate.settings.mode chime
hermes config set --force plugins.entries.hermes-response-gate.settings.platforms '["slack"]'
hermes config set --force plugins.entries.hermes-response-gate.settings.chat_ids '["C0123456789"]'
hermes config set --force plugins.entries.hermes-response-gate.settings.decision_model google/gemini-decision-2
```

   Scope `chat_ids` explicitly — empty means every chat on the listed platforms.

2. Ensure your API key (e.g. `OPENROUTER_API_KEY`) and Slack bot token (`SLACK_BOT_TOKEN`, if using Slack) are set in the gateway environment or `~/.hermes/.env`.

3. If you changed settings after enabling (or installed without `--enable`), reload:

```bash
hermes plugins disable hermes-response-gate && hermes plugins enable hermes-response-gate
```

Manual fallback (offline/air-gapped or debugging): clone the repo into the profile's plugins folder (`~/.hermes/plugins/hermes-response-gate`), then run `hermes plugins adopt hermes-response-gate` once so updates track git instead of classifying the copy as self-cloned.

### Portable Agent Plugins v1 package

The repository root is also a conformant [Agent Plugins v1.0.0](https://github.com/agentplugins/agent-plugins-spec/blob/main/spec/1.0.0.md) package: `plugin.json` (closed manifest field set, `$schema` = `https://agent-plugins.org/schemas/1.0.0/plugin.schema.json`), a bundled skill under `skills/hermes-response-gate/`, and an `mcp.json` with an empty server set. v1 defines only skills and MCP servers — gateway hooks are not portable — so other v1 clients get the skill/documentation, while Hermes itself keeps loading the native `plugin.yaml` plugin from the same directory (Hermes prefers `plugin.yaml` when both manifests exist, and the portable package otherwise installs and enables through the normal `hermes plugins install` / `enable` flow). Verify with `hermes plugins validate <path>`.

### Example configurations

**Generalist assistant (default — unrestricted):**

```yaml
plugins:
  entries:
    hermes-response-gate:
      enabled: true
      settings:
        mode: chime
        platforms: ["slack"]
        chat_ids: []
        expertises: []
```

**Domain-scoped assistant (e.g. Finance + custom topics):**

```yaml
plugins:
  entries:
    hermes-response-gate:
      enabled: true
      settings:
        mode: chime
        platforms: ["slack"]
        chat_ids: ["C0123456789"]
        expertises: ["Finance", "product", "hiring"]
        chime_question: "I can help with this thread — what would be most useful?"
```

Built-in descriptions are included for `Finance` and the finance topic codes `markets`, `valuation`, `accounting`, `cash_flow`, `budgeting`, `funding`, and `tax_regulatory`. Any other entry in `expertises` is passed through as free text.

## Decision chain

1. **Mention bypass**: `_is_for_me` checks `event.reply_expected`, `is_mentioned`, `<@bot_user_id>`, and `mention_patterns`. Matches cancel any open prompt, record bot activity, and pass through to normal dispatch.
2. **Gate call**: Sends `state` (including `expertises`, `latest_message`, `thread_transcript`, and engagement counters) to `<base_url>/api/alpha/decisions` and asks:
   - `expertise_fit` (`noul`): whether the assistant's configured `expertises` (or general usefulness when `expertises` is empty) fit the conversation.
   - `engaging` (`noul`): whether the message is addressed to or continuing with the assistant.
   - `chime_in` (`noul`): whether speaking up now adds material value.
   - `direct_reply` (`noul`): whether to reply directly instead of offering options.
   - `intent` (`choice`): `addresses_bot`, `follow_up_to_bot`, `directive_to_bot`, `domain_question`, `peer_chat`, `small_talk`, `other`.
   - `topic` (`choice`): log label (`technical`, `product`, `people_ops`, `planning`, `small_talk`, `other_topic`, plus configured finance labels).

   Engagement rule:
   - Imperative tasks and action lists such as *"once the build is done, proceed to deploy it"* count as `directive_to_bot` even if the model calls them peer chat.
   - `addressed = intent in ADDRESSED_INTENTS` (`addresses_bot`, `follow_up_to_bot`, `directive_to_bot`)
   - `question_ask = (intent in {"domain_question", "finance_question"}) and (chime_in >= threshold)`
   - Directives always engage. Other addressed messages engage when the assistant has participated in the thread, `can_reply` is true, or `engaging >= engaging_threshold`. Otherwise `question_ask` or both `chime_in >= threshold` and `expertise_fit >= fit_threshold` are required.
   - `mode = "reply"` when `addressed`, when (`direct_reply >= reply_threshold` and `can_reply`), or when the intent is a question (`domain_question` / `finance_question`) and `can_reply` is true — inside an engaged thread a question is a continuation, not a chime-in, so it is answered directly even if the model scored `direct_reply` low. With no prior engagement the prompt card remains the entry path. `"prompt"` otherwise.
   - `can_reply` is not only the state-window check: the model also scores `continuation` — whether the newest message continues an exchange between its author and the assistant, judged from the transcript (other humans in the window do not disqualify it when the assistant is the author's current interlocutor; an overnight gap does not lower it). At/above `continuation_threshold` (0.6) it engages and unlocks a direct reply on the same terms as `can_reply`, regardless of elapsed time. Engagement itself is evergreen: `can_reply` is true once the assistant has engaged in (or spoken in) the thread, however long ago — `seconds_since_engaged` is audit-log-only and no gap durations are sent to the model — so an overnight return continues the conversation instead of re-entering it via a choice card. Threads the assistant has never engaged in are unaffected: a question there still earns the prompt card when it engages. The computed 1:1 window check (`threads.transcript_continuation`, last `continuation_window_messages` lines are exactly one distinct human + the bot) is passed to the model only as a state hint (`recent_transcript_is_one_human_and_bot`); logged as `transcript_continuation` while `can_reply` keeps its raw state value and `continuation_probability` carries the model's score. Live probe on the original incident transcript: continuation=0.70 → reply; a peer-chat control (newest addressed to another human): 0.02 → silent.
   - A direct-answer request such as *"just answer my questions"* tells the agent to answer the newest unanswered question in the thread, not acknowledge the request. An options card does not count as an answer.

3. **Borderline tie-break**: If the gate verdict is `silent` and the scores are borderline (`chime_in >= 0.35` and `max(expertise_fit, engaging) >= 0.35`, or `chime_in >= 0.5` with a `domain_question`), a single `step_in` `noul` call can rescue `engaging` (it never vetoes an existing engage).
4. **Reaction**: On `prompt` or `reply`, asynchronously adds `reaction_emoji` (default `eyes`) to the triggering message. Requires the `reactions:write` Slack scope; on failure, disables reactions for 1 hour with one warning.
5. **Style call**: At wake time, a `style` choice call picks `full`, `brief`, or `clarify` and injects the corresponding instruction into the wake directive.

### Options drafting

When `mode == "prompt"`, `options_model` (for example, `deepseek/deepseek-v4.1-flash-1017` via `/api/v1/chat/completions`) drafts `options_count` short, thread-specific actions. If the call fails, times out, or returns fewer than two usable options, the gate falls back to `chime_options` so a prompt is never blocked.

## Settings reference

| Setting | Default | Description |
|---|---|---|
| `mode` | `chime` | `chime` (gate active) or `off` (pass-through) |
| `decision_model` | `typesafe/jev-1.14` | Decision model ID (must support the Decisions API; `model` is a reserved Hermes key) |
| `base_url` | `https://openrouter.ai` | Base URL for the Decisions and chat-completions endpoints |
| `api_key_env` | `OPENROUTER_API_KEY` | Env var (or `~/.hermes/.env` entry) for the API key |
| `slack_token_env` | `SLACK_BOT_TOKEN` | Env var (or `~/.hermes/.env` entry) for reading Slack thread/channel context |
| `platforms` | `["slack"]` | Platforms the gate applies to |
| `chat_ids` | `[]` | Chat IDs to gate; empty means every chat on the listed platforms |
| `expertises` | `[]` | List of topic names or areas the assistant should focus on; empty = unrestricted |
| `chime_question` | `I can help with this thread — what would be most useful?` | Prompt question text |
| `chime_options` | 4 static strings | Fallback options used when `options_model` fails |
| `options_model` | `deepseek/deepseek-v4.1-flash-1017` | Chat model that drafts context-specific prompt options |
| `options_count` | `4` | Number of options to request |
| `options_max_tokens` | `2000` | Token budget for options drafting (includes reasoning tokens) |
| `options_timeout_seconds` | `20` | HTTP timeout for options drafting |
| `threshold` | `0.5` | Probability bar for `chime_in` |
| `fit_threshold` | `0.5` | Probability bar for `expertise_fit` |
| `engaging_threshold` | `0.5` | Probability bar for `engaging` |
| `reply_threshold` | `0.5` | Probability bar for `direct_reply` |
| `reply_window_seconds` | `1800` | `0` disables the ever-engaged direct-reply unlock; any positive value enables it. Engagement no longer expires with elapsed time |
| `reply_min_gap_seconds` | `10` | Minimum seconds between direct replies in the same thread |
| `continuation_threshold` | `0.6` | Model `continuation` score at/above which a message counts as continuing an exchange with the assistant and is answered directly |
| `continuation_window_messages` | `10` | Recent transcript lines inspected for the 1:1 hint (`recent_transcript_is_one_human_and_bot`) handed to the model as state evidence |
| `wake_busy_wait_seconds` | `1800` | Max wait for a busy session before waking anyway (queue mode); direct replies arriving meanwhile coalesce into one wake. In `interrupt` busy mode an approved reply instead interrupts the running turn (rewrite + normal dispatch) |
| `wake_busy_poll_seconds` | `2.0` | Poll interval while waiting for a busy session |
| `bot_names` | profile name | Assistant names passed as hints for engagement detection and used in wake prompts; empty = the active Hermes profile name (e.g. `metis`) |
| `mention_patterns` | `["hey <name>", "<name>,"]` | Case-insensitive phrases that hard-bypass the gate; empty = derived from `bot_names` |
| `bot_user_id` | `""` | Slack user ID so `<@USER_ID>` mentions bypass the gate |
| `enable_reactions` | `true` | Add a reaction to the triggering message when engaging |
| `reaction_emoji` | `eyes` | Slack reaction emoji name |
| `prompt_timeout_seconds` | `300` | How long an open choice prompt stays answerable |
| `recent_thread_messages` | `30` | Thread replies fetched for context |
| `recent_channel_messages` | `30` | Recent channel messages fetched for context |
| `max_transcript_chars` | `6000` | Max conversation characters sent to the models and agent |
| `fail_mode` | `open` | `open` (pass through on model error) or `closed` (stay silent on error) |
| `bypass_prefixes` | `["/"]` | Message prefixes that always pass through |
| `timeout_seconds` | `10` | HTTP timeout for one decision call |
| `log_path` | `""` | JSONL decision log path (default: `~/.hermes/logs/hermes-response-gate.jsonl`) |
| `state_path` | `""` | Per-thread state path (default: `<plugin dir>/thread-state.json`) |

> **Note:** A legacy scalar `expertise` setting is still accepted for backward compatibility when `expertises` is omitted, and logs a deprecation warning at startup.

## Testing and CLI

Run the unit test suite:

```bash
python3 -m unittest discover -s tests
```

Test a single message against your configured settings from a shell without touching Slack:

```bash
python3 cli.py "Our deploy pipeline has been flaking on the cache step"
python3 cli.py --transcript-file thread.txt "Should we split this service now or wait?"
```

Turn the gate off immediately at any time:

```bash
hermes config set --force plugins.entries.hermes-response-gate.settings.mode off
hermes plugins disable hermes-response-gate
```

## Versioning and releases

Semantic Versioning (`vMAJOR.MINOR.PATCH` git tags; the same version string lives in `plugin.yaml` and `plugin.json`):

- **patch** — very small changes (fixes, docs, CI),
- **minor** — occasional small features,
- **major** — reserved for really major changes (none planned).

Bumps are automated by `scripts/bump_version.py` (stdlib only, like the plugin):

```bash
python3 scripts/bump_version.py patch --dry-run   # preview
python3 scripts/bump_version.py auto --commit     # infer from commit subjects since the last tag, commit + tag locally
git push origin main v<new-version>
```

`auto` maps `feat:`/`feat(scope):` commits to minor, `!`/`BREAKING CHANGE` to major, and everything else to patch. The same flow runs unattended from GitHub Actions: **Actions → bump-version → Run workflow** (choose `auto`/`patch`/`minor`/`major`); it runs the tests first, then commits the bump, tags, and pushes. A unit test enforces that both manifests carry the same SemVer, so drift fails CI.

## Lessons learned / gotchas

- **Prose cancels gateway clarify prompts.** `pre_gateway_dispatch` runs before the gateway's pending-prompt intercept; passing unrelated prose through while a card is open causes the gateway to treat it as "the user moved on" and cancel the card. The plugin owns the pending window: answer-shaped messages resolve the prompt, while unrelated prose is held and replayed after the prompt closes.
- **Never time-mute decisions.** Measuring a cooldown from an offer or a missed prompt silences active threads. Evaluate every message; only an *open* prompt suppresses posting a second prompt.
- **Own the prompt timeout.** The global `agent.clarify_timeout` (90 s) is too short for active multi-person threads. Running a plugin-owned wait loop (`prompt_timeout_seconds: 300`) prevents prompts from expiring mid-reply.
- **Fetch context directly and log its origin.** Adapter caches can return empty transcripts silently. Fetching directly from the platform API (`conversations.replies` + `conversations.history`) and logging `context=Nmsgs(...)` makes missing context immediately visible.
- **Keep prompt posting deterministic in the plugin.** Asking an agent turn to "call clarify first" is not a contract; the agent may answer directly instead. Posting the card in the plugin and waking the agent only after a selection guarantees consistent behaviour.
- **Never fail into a chime.** Decision-model timeouts or HTTP errors must never trigger offers (`fail_mode: open` passes through; `closed` stays silent).
- **Avoid reserved plugin setting names.** `model` is a reserved root key in Hermes plugin settings (`decision_model` is used instead).
- **Use the `hermes_plugins` logger prefix.** Gateway logging filters by component prefix; loggers without `hermes_plugins.` will not appear in `gateway.log`.
- **Record engagement before the wake, on every key the thread will use.** `deliver_wake` can block behind a busy session or refuse admission (`WakeNotAccepted`); stamping engagement only after a successful wake made every mid-task follow-up read `can_reply=False` and earn a choice card instead of an answer. Stamp before waking — on the channel key a top-level post uses *and* mirrored onto the thread key its replies use — and retry refused wakes with backoff. The mirror deliberately does not stamp `last_reply`, or the burst-gap guard would suppress an immediate child reply.
- **A busy session needs coalescing — or an interrupt, depending on busy mode.** The 👀 reaction fires at decision time, but the session is serial: each wake queued FIFO behind the running turn, frozen at decision time, so a burst of follow-ups cascaded into one stale answer per message, the last much later. Internal wakes (`deliver_wake`) explicitly never interrupt a running turn — a tagged (normal-dispatch) message does, when `busy_input_mode` is `interrupt`. So: busy + interrupt mode → the approved reply is returned as a `rewrite` of the message into its directive, and normal dispatch's busy handler interrupts the running turn and runs it next (the tagging behavior, without needing a tag). Busy + queue mode (or no busy resolver) → direct replies collect per session while the adapter's `_active_sessions` guard shows that session busy, and go out as one wake (newest message as trigger, earlier ones as context) when it frees — bounded by `wake_busy_wait_seconds`, after which the wake goes out anyway and FIFO admission orders it. Coalesce per session, never per state key: top-level posts share the channel state key but are different sessions. Refused wakes retry for ~9 minutes of backoff; a refusal proven permanent (`not_found` / `invalid_params`) aborts immediately.
- **Continuation is the model's call; the 1:1 window check is only a hint.** `can_reply` expired 30 minutes after the last reply, so an overnight follow-up question in a thread whose recent lines were only the sender and the bot — tagged `domain_question` with a low `direct_reply` score — fell through to the prompt card. A deterministic exactly-one-human check fixes that case but breaks the moment a second human speaks in the window. The model now scores `continuation` from the transcript (who is the author's current interlocutor; time gap irrelevant); at/above `continuation_threshold` it unlocks a direct reply even with other humans present. The computed 1:1 check remains as state evidence (`recent_transcript_is_one_human_and_bot`). Live probes: genuine incident 0.70 (reply at threshold 0.6), peer-chat control 0.02 (silent), synthetic other-human-in-window variant 0.33 (still prompts — the model is conservative there; the threshold is the tuning knob).
- **Engagement does not expire overnight.** Humans sleep and return the next day; a 30-minute `reply_window_seconds` expiry turned those returns into fresh prompt cards. `can_reply` is now evergreen per thread (engaged before, or bot activity seen — `reply_window_seconds=0` remains the explicit off-switch; its duration no longer gates anything) and gap durations (`seconds_since_*`) are audit-log-only, never sent to the model (`assistant_previously_engaged_in_thread` boolean instead). The prompt entry path is preserved where it belongs: threads the assistant has never engaged in still prompt on an engaging question (live probe: fresh two-human thread, fit=0.95/chime=0.76/cont=0.04 → prompt), and peer chat in an engaged thread still stays silent (cont=0.04, intent=peer_chat → silent).
- **Use `skip` rather than `[SILENT]`.** Dropping messages via `pre_gateway_dispatch` `{"action": "skip"}` avoids starting an agent turn altogether.

## Files

| File | Purpose |
|---|---|
| `plugin.yaml` | Hermes native plugin manifest, hook declaration, and `config_schema` |
| `plugin.json` | [Agent Plugins v1.0.0](https://github.com/agentplugins/agent-plugins-spec/blob/main/spec/1.0.0.md) portable manifest (closed field set: `$schema`, `name`, `version`, `description`, `author`, `repository`, `keywords`). Hermes loads `plugin.yaml` when both are present; portable clients read this file. |
| `mcp.json` | Agent Plugins v1 MCP configuration — present with an empty server set; the gate ships no MCP server |
| `skills/hermes-response-gate/SKILL.md` | Portable skill bundled with the package (install, decision modes, settings, troubleshooting for other v1 clients) |
| `__init__.py` | `register(ctx)`, `pre_gateway_dispatch` hook, pending-prompt handling, wake directives |
| `gate.py` | Decision engine: request builders, Decisions API transport, answer parsing, JSONL logging |
| `options.py` | Chat-model options drafter with fallback to `chime_options` |
| `prompt.py` | Choice prompt delivery, timeout loop, and card retirement |
| `threads.py` | Slack Web API context fetcher (`conversations.replies` + `conversations.history`) and per-thread state |
| `cli.py` | Shell CLI for testing gate decisions locally |
| `scripts/bump_version.py` | SemVer bumper for `plugin.yaml` + `plugin.json` (explicit or auto-detected from commit subjects; used by the bump-version Actions workflow) |
| `.github/workflows/` | CI: unit tests on push/PR-merge/manual; SemVer bump + tag via manual dispatch |
| `tests/test_gate.py` | Unit test suite |

## References

- [Hermes Hooks (`pre_gateway_dispatch`)](https://hermes-agent.nousresearch.com/docs/user-guide/features/hooks)
- [Hermes Plugins](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins)
- [OpenRouter Decisions API](https://openrouter.ai/docs/guides/features/decisions)
- [Slack Web API (`conversations.replies`)](https://api.slack.com/methods/conversations.replies)
