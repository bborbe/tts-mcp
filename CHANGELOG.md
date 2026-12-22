# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

- docs: mark the server as retired in the README. [bborbe/tts](https://github.com/bborbe/tts) supersedes it; the Claude Code plugin stays here for now.
- fix: `/tts-mcp:restart` and the voice playbook name the launchd job of the new server, `com.github.bborbe.tts`. The old label would have started the retired server next to it.

## v0.28.1

- fix: the default-output-device watcher holds its process restart for 60s (`flap_grace_s`) after a sustained device switch and cancels it when the device reverts to the boot device inside that window. A sustain debounce alone still restarted the process twice for a device that left and returned — measured 2026-12-08, the Audeze Maxwell USB dongle dropped to the built-in speakers and returned ~32s later, producing two process starts 30s apart (`171 -> 105`, then `104 -> 204`) — and every restart drops every connected MCP client, so the operator saw all sessions lose the server. A new device that is still the default when the window closes restarts exactly as before; the cost is that a genuine switch keeps the old HAL binding for up to 60s.

## v0.28.0

- feat: the server drops every resident model after `idle_unload_seconds` (default 600; `0` disables) of an empty work queue, releasing the ~3 GB a loaded Qwen3-TTS model holds. The audio worker waits on its queue with a timeout and, once the window elapses and no message is playing, drops the cached `LoadedEngine`s, calls `mx.clear_cache()` and clears `_loaded_engines` — so `/voices` reports `"loaded": false` rather than claiming a model that is gone. The next `say` reloads lazily through the registry, so an unloaded server costs one cold load (~1-3 s) on its next utterance and nothing else. The unload only runs between work items on the audio worker thread — MLX GPU streams are thread-local — so no synthesis is ever in flight, and a cached load *failure* survives the unload instead of turning every later request into another ~20-second failed load.

## v0.27.0

- feat: `temperature` and `seed` are per-engine config keys for the qwen3 engine, and an unrecognised `language` now fails at startup instead of silently disabling language conditioning. Every request was sampled at the library defaults (`temperature=0.9`, unseeded), so each utterance was an independent draw and roughly one in ten degenerated — replaying re-sampled, which is why a replay usually came back clean. Both keys are threaded into `generate_custom_voice` and omitted when unset, so an unconfigured engine calls the model exactly as before; `seed` seeds MLX's process RNG rather than passing a kwarg, because `generate_custom_voice` has no `seed` parameter. Separately, `generate_custom_voice` leaves `language_id` unset when the value is missing from the model's `codec_language_id`, which falls through to the `codec_nothink_id` prefill and lets the model infer the language from the text — a typo therefore degraded output with no error. The configured language is now validated at startup against `talker_config.codec_language_id` for every configured engine (`auto` stays accepted; an unreadable or corrupt model config still only marks a non-default engine unavailable, so an undownloaded model cannot take the server down — only a bad `language` value aborts startup, and it is raised as its own `UnsupportedLanguageError`). `temperature` must be greater than 0 and at most 2, and `seed` must not be negative. The README documents both keys, and the multi-engine example no longer pairs `language: German` with an English default voice.

## v0.26.2

- chore: restate the do-not-merge contract exemption sentence in the required check

## v0.26.1

- fix: resolve the `wezterm` binary explicitly instead of trusting `PATH`. WezTerm.app installs no symlink into any directory on the launchd agent's `PATH`, so `subprocess.run(["wezterm", …])` raised `FileNotFoundError` in production while working from an interactive shell — every row resolved to no pane, so no jump control ever rendered and the feature was dead on the running server despite passing its tests. The candidate list tries a bare `wezterm` first (an operator's own `PATH` wins) and falls back to the Homebrew, `/usr/local`, and app-bundle locations.

## v0.26.0

- feat: every voice-message row carries a jump control back to the Claude session that spoke it. The MCP `say` handler already read the caller's session id from the request headers and discarded it; it is now stored on the message record (and restored on reload — `load_persisted` rebuilds records field by field, so the field had to be added there too or it would vanish on the next restart). `GET /state` resolves each row's pane in one batched pass and exposes it as `jump_pane`; the UI renders the control only when a pane resolves, so a session that has exited or has no WezTerm pane shows no button rather than one that fails on click. `POST /jump/{message_id}` re-resolves the pane at click time and proxies the activation to the fleet-jump server, whose shared credential never reaches the browser.

## v0.25.2

- chore: pin the interpreter to a uv-managed CPython (`[tool.uv] python-preference = "only-managed"`, `.python-version` 3.12.13). The launchd server executed Homebrew's `python@3.12`, so a `brew upgrade` of that formula deleted the Cellar revision out from under the running process; macOS TCC then denied it every path under `~/Documents` and `POST /say` failed with `PermissionError` on the state write while `/health` stayed green — five hours of silence with a healthy-looking server. A uv-managed interpreter lives in `~/.local/share/uv/python/`, which Homebrew never removes.

## v0.25.1

- fix: the audio-device watcher now restarts the process only after the same new default output device is reported on 3 consecutive polls (~6s at the 2.0s interval), instead of on the first differing poll. Transient HAL blips restarted the server ~808 times, each reloading the model and cutting speech in flight; the docstring already promised the sustained-change behaviour, but the code never implemented it.

## v0.25.0

- feat: a direct question from the operator is now answered by voice in every active mode. The playbook's Answers column gated the spoken answer on the ACTION test and marked `interview` "screen only", and `commands/on.md`, `commands/attention.md` and `commands/interview.md` repeated the same gating — so a session could read any of the four and withhold an answer the operator had just asked for. All four now state that a question asked is answered aloud in 1–3 sentences, gist first, while the ACTION test continues to gate only what is spoken *unprompted*. Aligns the plugin's docs with the `voice-mode.py` hook (`~/.claude` commit `5d79cf3`), which already injects this rule.

## v0.24.0

- feat: launchd hardening after the 2026-10-17 kernel panic, which a `KeepAlive` crash loop at launchd's 10 s default throttle preceded. The duck helper plist template now carries `ThrottleInterval` 30 and `SoftResourceLimits.NumberOfFiles` 4096, and a new idempotent `make launchd-baseline` sets the same two keys on the hand-installed `com.bborbe.tts-mcp` server plist and reloads it. `duck-helper-agent` now waits for the asynchronous `bootout` to finish before `bootstrap` (new `launchd-wait-gone` target), which previously could fail with `5: Input/output error`.

## v0.23.0

- feat: Optional `speed` config key (default `1.0`) plays utterances faster or slower. The change is applied by a pitch-preserving time-stretch (WSOLA, in `src/tts/timestretch.py`) rather than by resampling, so a faster voice keeps its pitch instead of sounding like a chipmunk. It works in both playback modes: the streaming path feeds chunks through the stretcher as they are generated and keeps its low latency, at the cost of a small algorithmic delay (one frame plus the search radius, ~50ms at the default settings); the buffered path stretches the finished utterance in one pass. The saved WAV is written from the stretched audio, so it matches what was heard. The key is optional, so a config without it behaves exactly as before, and a value of exactly `1.0` bypasses the stretcher entirely.

## v0.22.2

- fix: pausing speech now releases the duck immediately, so other applications' audio returns to full volume instead of staying quiet for the whole pause; resuming re-applies it. The release bypasses `hold_ms`, which exists only to bridge back-to-back utterances, and a cancel out of a pause leaves the audio up rather than re-ducking a voice that is about to stop.

## v0.22.1

- docs: README no longer describes a TypeScript relay or lists Node.js as a prerequisite. Rollout note: a Claude Code session started before its config switched to `/mcp` keeps its already-running stdio relay, but if it respawns the relay (an `/mcp` reconnect) the respawn fails because `mcp/` is gone — restart the session to pick up the HTTP config and `headersHelper`.
- fix: `scripts/claude-session-headers` stops walking cleanly when `ps` cannot read a parent pid, instead of printing a shell error.

## v0.22.0

- refactor: Remove the per-session stdio relay (`mcp/`, its `mcp-typecheck`/`mcp-test` targets and CI's Node setup); MCP is served by the FastAPI server at `/mcp`. Configs point at `http://127.0.0.1:12000/mcp` (`type: http`) instead of `npx -y tsx …/tts-mcp.ts`. README and the voice playbook describe the in-server endpoint and header-based attribution.
- feat: Add `scripts/claude-session-headers`, a `headersHelper` for the `/mcp` config. Claude Code sends no session header on HTTP MCP requests, so the helper — run once per connection as a child of the session's `claude` process — reads that process's `sessionId` from `~/.claude/sessions/<pid>.json` and supplies `X-Claude-Code-Session-Id`, which the server resolves to the session's name. Without it every `say` over `/mcp` is unattributed.
- docs: `/tts-mcp:restart` and `/tts-mcp:selfcheck` describe the stale-connection case as the HTTP MCP session lost on a server restart (fix: `/mcp` → Reconnect) instead of a wedged relay.

## v0.21.0

- feat: Serve MCP from the FastAPI server at `/mcp` (StreamableHTTP) with the same six tools as the stdio relay (`say`, `get_status`, `get_voices`, `pause`, `resume`, `cancel`), so sessions can share one endpoint instead of spawning a relay each. Each tool calls the same function as its HTTP route. `say` attributes the utterance to the calling session by resolving the `X-Claude-Code-Session-Id` header against `~/.claude/sessions`, falling back to `sender`. The stdio relay in `mcp/` is unchanged. Tool bodies run in the threadpool, as the HTTP routes do, so a history write never stalls other sessions. The MCP app is mounted at the root, so a path no route matches now gets its plain-text 404 instead of FastAPI's JSON `{"detail": "Not Found"}`.

## v0.20.0

- feat: **back-to-back messages keep the music ducked instead of letting it rise between sentences.** The client now defers the release by a new required `duck.hold_ms` (default `1000` in `config.yaml`, max `60000`): `unduck` only schedules it, and a `duck` inside the window cancels it. With `stream: true` the next message spends a few seconds generating before it plays, and v0.19.0 brought the music back up in that gap. The playback thread no longer waits on the fade-up either, so a slow release no longer adds silence between messages. **Configs with `duck.enabled: true` must add `hold_ms`**, or the server refuses to start.
- feat: **separate attack and release fades.** `duck.fade_ms` is replaced by `fade_down_ms` (attack, default `100`) and `fade_up_ms` (release, default `500`): the music drops fast so the voice's first words are clear, then returns gently. Picked by ear against three variants (0 / 150 / 500 ms). **Configs with `duck.enabled: true` must rename `fade_ms`** to the two new keys; the helper protocol is now `duck <level> <fade_down_ms> <fade_up_ms> [pid ...]`.
- fix: **music no longer stays ducked if the server dies mid-utterance.** The helper checks once a second whether the process it was told to spare still exists, and releases the duck when it is gone. Before this, a server crash or restart while ducked left other audio at `level` until the helper itself restarted. Engine calls now run on one serial queue, so this watchdog and socket commands never touch the tap at the same time.
- docs: README section on ducking: config keys, `make duck-helper-agent` / `duck-helper-agent-remove`, the audio-capture prompt, and how to read the helper's `status`.

## v0.19.0

- feat: **other applications' audio now ducks while the voice speaks.** A new `duck:` config section (`enabled`, `socket`, `level`, `fade_ms`) ramps every other app down to `level` (default `0.25`) for the duration of an utterance and back up afterwards, so music stays audible underneath the voice instead of competing with it. The ducking is performed by a new Swift helper (`helper/main.swift`, built and installed with `make duck-helper-install`, kept running by a launchd agent installed with `make duck-helper-agent`) rather than by the Python process, because a CoreAudio process tap requires the `kTCCServiceAudioCapture` grant and macOS only grants that to a code-signed app bundle — a uv-launched Python process cannot hold it, and a process *spawned* by that Python inherits the parent's TCC identity, so it cannot hold it either. The helper is therefore launched separately and driven over a unix socket, and the server sends `duck`/`unduck` from `AudioPlayer._run` so the cancel and error paths restore the music too, not just a clean finish. The tap is global but excludes two processes: the TTS server, which sends its own pid with every `duck`, so the voice stays at full volume; and the helper itself. Without that self-exclusion the tap captures the helper's own re-rendered output and `mutedWhenTapped` silences it, so the music cuts out instead of ducking. The tap is rebuilt whenever the exclusion set changes, for example when the server restarts under a new pid. The tap uses `mutedWhenTapped`, so a helper that dies releases the audio by itself rather than stranding the machine at low volume, and a device change rebuilds the tap lazily on the next utterance. Ducking is best-effort: with no helper running, playback proceeds unducked and a single warning is printed. **Off by default** — run `make duck-helper-agent`, allow the audio-capture prompt on first use, then set `duck.enabled: true`.

## v0.18.1

- fix: **`GET /status/{message_id}` now reports the voice actually used.** `StatusResponse` declared a `voice` field the handler never populated, so it always came back `null` — including through the MCP `get_status` tool, which relays to this endpoint. `GET /state` was unaffected, since its `to_response` helper did pass the field, which is why the gap stayed invisible. Surfaced while verifying v0.18.0's `allowed_voices` substitution: the allowlist worked and `GET /state` showed the substituted voice, but `get_status` reported nothing — leaving a caller unable to see what was actually spoken, and the substitution observable only in the server log.

## v0.18.0

- feat: **a per-engine `allowed_voices` allowlist, so a voice you dislike cannot reach playback.** Each block under `engines:` may declare `allowed_voices`; a `/say` request naming a voice outside that list is synthesised with the list's first entry rather than rejected, and the substitution is logged at error level. `GET /state` reports the voice actually used, so a caller always sees what was spoken. The list is enforced at `POST /say` — the one choke point the MCP relay, the CLI and a bare `curl` all pass through — so guarding the relay alone would have left a direct POST unrestricted. An `allowed_voices` entry the engine cannot synthesise fails at startup rather than becoming a silent no-op at request time, and a top-level `allowed_voices` (the flat `engine:`/`model:` form cannot carry a per-engine list) is rejected rather than silently ignored. Omitting the key — or leaving the list empty — keeps every voice the engine offers reachable, so existing configs are unaffected and restricting stays opt-in. This substitution is a deliberate, scoped carve-out from `CLAUDE.md`'s "fail fast — never swallow errors" / "never silently fall back to a default": it is not silent (every substitution is logged) and everything else on the `/say` path still fails fast.
- fix: **naming an engine without naming a voice no longer 400s when that engine's default differs from the global one.** `/say` resolved the fallback from the top-level `default_voice`, so `{"engine": "voxtral"}` with no voice was rejected whenever the global default (`ryan`) was not a voxtral voice — the per-engine `default_voice` was parsed and validated at startup but never read at request time. The fallback now resolves from the requested engine's own `default_voice`.

## v0.17.1

- fix: **message rows no longer wrap onto a third line when the sender is long.** v0.17.0 made the sender a full Claude Code session name, which can outrun the row and wrapped the status/engine/name line — pushing the message down and reading as three lines where there should be two. The meta row is now `nowrap` and only the sender gives way: it truncates with an ellipsis and keeps the whole name in its `title`, so the attribution stays reachable on hover. The current-message header gets the same treatment. `escapeAttr` is added alongside `escapeHtml`, which goes through `textContent` and so does not escape quotes — safe for element text, unsafe in an attribute value.

## v0.17.0

- feat: **TTS messages are attributed to the real Claude Code session instead of a caller-chosen string.** The relay now resolves its own session name once at startup — walk the `ppid` chain to the ancestor whose `comm` is `claude`, read `~/.claude/sessions/<pid>.json`, take `name` — and that name wins over the caller-supplied `sender`, so the web UI and `GET /state` can no longer be misled by a poor label like `"worker manager"`. The caller's value is kept as secondary detail on the relay's log line rather than dropped; the `/say` wire shape is unchanged. Resolution is best-effort and cached at startup: a miss degrades to the caller's `sender`, then to null, and can never block or delay a `say`. That is a deliberate, scoped carve-out from `AGENTS.md`'s "fail fast — never swallow errors" — it is not silent (a miss is logged at error level) and request failures on the `say` path still propagate. `references/voice-playbook.md` is repointed accordingly: `sender` is now a fallback, not the displayed label.

## v0.16.0

- feat: **`/tts-mcp:on` no longer speaks every substantive answer** — the playbook's Answers column was an unconditional licence, which produced 20+ spoken interruptions in a single session with the large majority carrying nothing the operator had to act on. It now defers to the ACTION test in `Attention Costs Operator` (`~/.claude/CLAUDE.md`), referenced by name rather than restated so the two cannot drift. `commands/on.md`'s description and body are repointed the same way.
- feat: **new `/tts-mcp:attention` mode** — attention signals only, never an answer gist, for reserving the voice channel to what you must act on. `references/voice-playbook.md` gains its table row plus the `on` vs `attention` distinction. No hook change: `hooks/voice-mode.py` validates only `OFF_MODES` and passes any other mode string through unmodified.

## v0.15.0

- refactor: **`/tts-mcp:voice-selfcheck` is renamed `/tts-mcp:selfcheck`** — the last command still carrying the `voice` prefix, and the prefix was misleading: it verifies the *audio path* (server reachable, queue moving, device bound), not the voice mode. `restart.md` and `references/voice-playbook.md` are repointed; behaviour is unchanged. With this, no command in the plugin is named after the mode dial that was removed.

## v0.14.0

- feat: **the voice command surface is now one command per thing.** `/tts-mcp:voice` is gone; in its place: `/tts-mcp:on` (attention signals plus a spoken gist of every substantive answer), `/tts-mcp:interview` (every question needing input, read aloud one at a time), `/tts-mcp:off`, `/tts-mcp:status`, `/tts-mcp:restart`. The old surface overloaded one word — `on` meant attention-signals-only as a mode arg, but narrate as a command, so re-running `/tts-mcp:voice on` after `/tts-mcp:on` silently downgraded you. There is no mode dial left to get wrong, and nothing overlaps.
- feat: the **speaking playbook moved to `docs/voice-playbook.md`** — the canonical rule source the commands read at runtime, instead of a skill body that was also carrying the mode dial. `skills/voice/` is deleted; all five commands point at the doc.
- fix: `/tts-mcp:restart` now carries the **wedged-relay** case — which a restart cannot fix and can in fact cause. `mcp__tts__say` erroring `health_check_unreachable` **while `curl <url>/health` from a shell returns `{"status":"ok"}`** means the session's MCP relay is stale against a restarted server; reach for `/mcp`, not another restart. Observed 2026-09-06, where that contradiction cost a server restart, a health-poll loop, an HTTP-fallback detour and process forensics before `/mcp` fixed it in one call. (Carries forward the content of the still-open `fix/voice-wedged-relay-diagnostic` PR, which this supersedes — it was branched before v0.13.0 and is now `CONFLICTING`.)
- docs: `/tts-mcp:interview` now says plainly what it does **not** do — one state file holds one mode, so `interview` and `on` are mutually exclusive, and a driving session hears the questions but not the answers. That is a real gap for hands-free use, recorded rather than papered over.

## v0.13.0

- feat(voice): **the voice mode now persists for the whole session** instead of fading as the conversation grows. A skill cannot hold a mode across turns on its own, so the mode is written to a per-session state file (`~/.claude/state/voice/<session-id>.json`) and re-injected on every prompt by a `UserPromptSubmit` hook (`~/.claude/hooks/voice-mode.py`). Because the hook re-fires each turn, the mode also survives `/compact` — the turn after a compact re-arms it identically. Keyed on the session id, so one session's toggle never reaches another, and it costs one short line per turn.
- feat(commands): new **`/tts-mcp:on`** and **`/tts-mcp:off`** — a two-command toggle for the common case. `on` sets `narrate` (attention signals plus a spoken gist of every substantive answer); `off` clears it. Nothing collapsed: `/tts-mcp:voice on|narrate|interview|off|status|restart` keeps the full surface.
- fix(voice): **removed the "never speak when the user is clearly sitting there watching it scroll by" rule.** It was the direct cause of the reported "first utterance, then silence" symptom — the activation line spoke, then the skill's own silence rule suppressed every answer after it. An explicit `on` / `narrate` / `interview` *is* the request; the skill now says to speak even while the user watches. The `narrate`-owed-but-went-unspoken failure is called out as the thing this mode exists to prevent.
- docs(voice): the **Persistence note** now names the state file and hook as the supported path, and records why the two rejected alternatives were rejected — a `~/.claude/CLAUDE.md` rule (fleet-wide, so it cannot express a per-session toggle; it silently outranked the mode arg, and was deleted 2026-09-11) and an output style (`outputStyle` is stored per *project*, so selecting one makes every concurrent session speak; `Voice Narrate` deleted 2026-09-15, `Voice On` kept only as the Boss vault's project default).
- docs(voice): added the `## Prerequisites` and `## Success Criteria` sections the Skill Writing Guide requires, and scoped the "sole authority" claim to spoken-output **volume** — the global `Voice Chat Brevity` rule governs spoken *length* and composes with it. Also flags that `/tts-mcp:on` (→ `narrate`) and `/tts-mcp:voice on` (attention signals only) set **different levels**, so re-running the latter silently downgrades the former.

## v0.12.0

- feat(server): message history now **survives a server restart** — every status transition persists the full `statuses` dict to `data/history.json` (atomic temp-file write), and startup restores it via `ServerState.load_persisted`. Anything that was mid-flight (queued/loading/playing/paused) when the server stopped is demoted to `cancelled` on load: its work item lived only in the in-memory queue and can never play. Eviction still applies, so the persisted history is bounded by the same `STATUS_TTL_SECONDS` as the in-memory one. Was previously "Out of Scope" in the pause/resume/UI task — now closed.
- feat(web): the **Pause/Skip/Skip all controls now sit at the top of the status card**, above the current-message text, so they stay reachable without scrolling past a long message.
- feat(web): new **Skip all** button — `POST /cancel` with `all: true` stops the playing message and drops everything still queued behind it, in one click.

## v0.11.1

- fix(skill): `/tts-mcp:voice` no longer prescribes an HTTP fallback when the `mcp__tts__say` binding is missing — **MCP or nothing**. A missing tool is the session's MCP config in force, and in a Discord-answered session the tts server is removed from the tool set on purpose (`--strict-mcp-config`) — so a "dropped binding" there is the guard working, not a fault. Calling the HTTP endpoint routed around exactly that guard: the reply was already spoken into the call by the assistant itself, so the fallback only added a duplicate voice on the laptop speakers (observed live 2026-09-03).

## v0.11.0

- feat(server): `GET /state` now returns a `pending` list — messages accepted by `POST /say` that are queued/loading but not yet finished, oldest first, capped at 25 (same `RECENT_HISTORY_LIMIT` as `recent`). A message is now visible in the web UI from the moment it is accepted, instead of being invisible until playback starts (`recent` only held completed messages and `queued` was just a count). Replays are excluded for consistency with `recent`.
- feat(web): the history list now renders three distinct lifecycle states with separate badges — **queued**, **playing**, **played** — so what is waiting, what is speaking, and what has been said are legible at a glance. Each entry carries its state from `/say` acceptance onward.
- feat(server,web): **Pause now works even when nothing is playing.** `POST /pause` with no `message_id` arms a queue-wide hold — even at idle — and the audio worker does not start new playback while it is armed, so messages accepted during the hold stay queued. `POST /resume` clears the hold and the backlog plays through. `GET /state` reports the hold as `paused: true`, and the web UI shows it at idle (Pause enabled, Resume restores).

## v0.10.1

- fix(skill): The `voice` skill now states the `sender` rule as an imperative playbook rule ("Pass `sender` on every call, no exceptions") alongside the other always-rules, instead of describing it in a standalone section. The field shipped working in v0.9.0 and was still null on essentially every real message: the session that authored the descriptive section did not pass `sender` on a single one of its own `say()` calls, while following every imperative rule in the same file. Wording was the whole defect.
- fix(web): A message with no `sender` now renders as `unknown` in both the current-message header and the history entries, instead of rendering nothing. A blank was indistinguishable from "the field does not exist", so the attribution gap above hid itself for two releases.
- fix(web,server): Replaying a message no longer adds it to the recent-message history. `POST /say` accepts a `replay` flag, `MessageStatus` carries `is_replay`, and `GET /state` filters marked messages out of `recent`. A replay is the same utterance heard again, not a new message — and re-listing it let replays evict the very messages the listener was replaying to catch up on. Playback, attribution (`replay · <sender>`) and `GET /status/{id}` are unchanged: the replay still really happened and is still individually reachable.

## v0.10.0

- feat: Add a **Replay** button to each recent-message entry — re-queues that message with its recorded `text`, `voice`, and `engine`, so it sounds like the original rather than falling back to whatever the defaults are at replay time. `MessageStatus` and `StatusResponse` now carry the resolved `voice` (only `engine` and `sender` were tracked before), which is what makes a faithful replay possible. The replay is attributed as `replay · <sender>` so history stays honest about which entries were replays.
- feat: Show the last **25** finished messages instead of 10, via a named `RECENT_HISTORY_LIMIT`. Paired with the TTL change below, so the 25 are actually reachable.
- feat: Raise `STATUS_TTL_SECONDS` from 1 hour to 24, so a full working day of messages stays replayable. This is the real ceiling on Replay: `evict_expired()` drops a finished message's status once the TTL passes, and with it the text/voice/engine the Replay button needs — an evicted message has no entry and therefore no button. `MessageStatus` holds only short strings, so a chatty day costs a few hundred KB.
- fix: A disabled Pause/Skip button no longer looks pressable. At `opacity: .45` the accent blue still read as live and `cursor` stayed `default`, so clicking Pause while idle swallowed the click with no feedback — indistinguishable from a broken Pause (reported 2026-08-29). Disabled buttons now use the muted background and `cursor: not-allowed`. Pause/resume itself was verified working end-to-end and is unchanged.

## v0.9.0

### Added

- feat: speech can now be paused and resumed. `POST /pause` and `POST /resume` (plus the `pause`/`resume` MCP tools and `scripts/tts-pause`/`scripts/tts-resume`, aka `make pause`/`make resume`) hold the current utterance where it is and continue from the exact same point — no position bookkeeping, the player simply stops writing between its ~100ms slices. Pause never blocks cancel: a paused message stays cancellable, and a cancel lands within one slice even while paused. This closes the gap the skip-cancel work (v0.8.0) left open: stale narration could be skipped but not temporarily held, so a message that suddenly matters either played over the interruption or was lost entirely.
- feat: messages are now attributable. `POST /say` (and the `say` MCP tool) accept an optional `sender`, stored on the message and surfaced in `GET /status/{id}` and the new `GET /state`. The `voice` skill auto-tags every utterance with the session tag, so with several local and cloud sessions interleaving it is clear which session said what.
- feat: a `GET /state` endpoint reports what is playing/paused now, the recent message history (with sender), and the queue depth — the data behind both new surfaces.
- feat: a small web UI served at `/` on the server (open `http://127.0.0.1:12000/`) polls `/state` and shows the current status, message history with senders, and Pause/Resume/Skip buttons.
- feat: a Hammerspoon menu bar module (`~/.hammerspoon/tts.lua`) polls `/state` and offers a Pause/Resume toggle, the current/last message and sender, and a link to open the web UI — quick control without dropping into a terminal or waiting for an agent to be idle.

## v0.8.2

### Changed

- docs: the `voice` skill's `restart` procedure now distinguishes a dropped MCP tool binding from a stale audio device before restarting anything. Both present identically — voice simply stops — but only the device case is fixed by `launchctl kickstart`, and the old procedure assumed it: all four steps targeted the server. When the binding is what dropped, the restart "succeeds" (fresh process, `/health` returns `ok` in about a second) while `mcp__tts__say` is still missing, because the tool list belongs to the MCP client in the Claude Code session, not to the server process — so a green health check reads as a fix while the user still hears nothing. The skill now leads with a one-call triage (`No such tool available` → binding, restart Claude Code; a `message_id` returned but silence → device, restart the server) and documents the `POST /say` HTTP fallback that keeps speech working for the rest of a session whose binding has dropped. Observed 2026-08-22.

## v0.8.1

### Changed

- docs: the `voice` skill now forbids describing speech that was never sent. It already required a spoken gist for every substantive answer in `narrate`, and listed what must never be spoken aloud, but nothing covered the inverse failure — writing "spoken now", or narrating the utterance in the reply, while `mcp__tts__say` is never called. That reads correct on screen and is silent to a user who has walked away from it, which is exactly the case `narrate` exists for. The intent to speak gets written down instead of executed, so the reply looks right and nothing is heard. Observed in a live session and corrected by the user with "Always use the voice tool."

## v0.8.0

### Added

- feat: speech can now be skipped. `POST /cancel`, the `cancel` MCP tool, and `scripts/tts-skip` (aka `make skip`) stop the utterance that is playing and start the next queued message immediately; `all: true` also drops the queue behind it. Previously a long message had to be heard to the end — the audio worker had no interruption path at all, and the player's blocking per-chunk write meant even stopping the queue would not silence the current utterance. Playback now stops within ~100ms (audio is written in slices, and the cancel event also stops MLX generation so no GPU time is spent on audio nobody will hear), and a cancelled message saves no WAV. Cancelling a message that is still queued drops it before it is ever synthesized. Cancel events are owned per message, so a cancel that lands as one utterance ends can never silence the next one. `scripts/tts-skip` is a dependency-free curl wrapper meant for a global hotkey, so skipping does not wait for an agent to be idle enough to call the MCP tool.

### Changed

- refactor: the MCP relay's environment reads and logging moved out of `mcp/tts-mcp.ts` into `mcp/config.ts` and `mcp/logger.ts`. `process.env` was read at module scope, before anything could validate it, so a bad value surfaced as a confusing failure elsewhere; config is now resolved on demand and a missing key names the file it was expected in. Tool handlers log one JSON object per line to stderr instead of unstructured `console.error` text — stdout stays reserved for the MCP JSON-RPC frames, and connection failures are now logged rather than only returned to the caller.

## v0.7.0

### Added

- feat: the `voice` skill now requires every spoken message to carry a short tag naming its subject, placed after the mandatory throwaway lead word (`"Okay. ORB DE40 — closing posted."`). One server serves every Claude Code session from a shared queue, so with several sessions open their speech interleaved with nothing to distinguish them — an unlabeled utterance could not be attributed to a session, task, or repo. The tag is drawn from the session's anchor task, falling back to its parent goal or the repo in play, shortened to 2–4 distinctive words and reused verbatim for the whole session.

## v0.6.1

### Added

- chore: CI can now be triggered by hand via `workflow_dispatch`. Previously the workflow ran only on `push` and `pull_request`, so a run orphaned by a GitHub Actions incident could not be retried at all — `gh run rerun` rejects a run that is not `completed`, and the stuck run reported `queued` indefinitely while `gh run cancel` claimed it was already complete. The only remaining way to get a fresh result on `main` was an otherwise pointless commit.

## v0.6.0

### Added

- feat: per-request engine selection with lazy model loading. `config.yaml` gains an optional `engines:` mapping (with `default_engine:`) declaring several engines at once, and `POST /say` plus the `say` MCP tool gain an `engine` field. Only the default engine is loaded at startup; another engine's model loads the first time a request names it, so a config declaring both families costs one model of memory until someone actually uses the second. Previously the engine was fixed by a single `engine:` key bound at process start, and one server process serves every client — so choosing a backend meant editing config and restarting, dropping in-flight audio for everyone.
- feat: `GET /voices` reports per-engine detail alongside the existing flat `voices`/`default_voice` fields — each engine's voices, language, whether it supports `instruct`, whether its model is resident, and whether it is available at all. The flat `voices` list is now the union across available engines.
- feat: new `loading` message status, set while a request waits on its engine's model. Previously such a request reported `playing` while silent, since the status flipped at dequeue rather than at first audio.
- feat: `/engine` skill — picks which engine Claude speaks with for the rest of the session (`qwen3` / `voxtral` / `default` / `status`). This is the only part of engine choice that can be per-session: one server serves every client and caches each model, so the server itself is never "switched" — the `engine` field on each `say` is. Two sessions can therefore speak with different engines against one server. The skill also pairs the voice to the engine, since voice names do not overlap across families (`ryan` is qwen3-only, `casual_male` voxtral-only) and a mismatch is a 400.

### Changed

- feat: `instruct` paired with an engine that does not support it is now rejected with a 400 at request time. It previously returned 202 and failed inside the worker — after the caller had stopped looking — and would pointlessly load the model first.
- fix: a failed lazy engine load no longer kills the audio worker. The startup load path signals `ready_queue` and stops the worker on failure, which is right for a broken default engine but would have let one unreachable non-default engine brick playback for every session. The two paths are now distinct: lazy failures are recorded on the item and the engine, and the worker keeps serving.
- fix: a failed model load is cached rather than retried. Repeating a load that takes ~20 seconds to fail on every request is worse than surfacing the original error immediately; recovery is a server restart.

### Notes

- The single-engine `engine:`/`model:`/`language:` form keeps working unchanged. Declaring both forms at once is an error rather than one silently taking precedence.
- No eviction: resident models are never dropped. Streaming hands a live generator to the playback path, so releasing a model mid-stream is a use-after-free-shaped bug, and freeing MLX buffers from the wrong thread reintroduces the thread-affinity problem the single-worker design exists to avoid.
- `sample_rate` stays global. A per-engine value is accepted only if it matches; the output stream and loudness meter are built once per worker, so a differing rate would pitch-shift audio and mis-meter loudness.

## v0.5.1

### Fixed

- fix: `/voice` now declares `argument-hint` frontmatter, so the CLI shows `[on|narrate|interview|off|status|restart]` while typing. The skill has always taken args and the modes were listed in the description, but without the dedicated field the picker rendered no hint — leaving the six modes discoverable only by opening SKILL.md.
- fix: the skill's `description` is now YAML-quoted. It ends with `Args: on | narrate | …`, and a bare `": "` inside an unquoted plain scalar is invalid YAML — `yaml.safe_load` rejected the whole frontmatter block with "mapping values are not allowed here". Claude Code's own parser is lenient enough to load it anyway, so the breakage was invisible in normal use, but any strict-YAML consumer (linter, audit tooling, generator) choked on the file. Present since the description first gained an `Args:` suffix.

## v0.5.0

### Added

- feat: `narrate` mode — `/voice narrate` speaks a 1–3 sentence gist of every substantive answer on top of the attention signals `on` already covers. Fills the gap that made `/voice on … explain X` land the explanation on screen only: the user turned voice on precisely because they wanted the answer in their ears. Never speaks the reply verbatim; the screen still carries the detail.

### Changed

- feat: the skill is now the **sole authority on spoken-output volume**. The rationale and prohibitions previously carried by an always-on `~/.claude/CLAUDE.md` rule (screen is the detail channel, voice the attention channel; ~150 wpm playback; no acks, no tool-call chatter, no reading code aloud) now live in a `## How much to speak` section with a per-mode capability table. Two sources of truth meant the memory rule silently outranked whatever mode the user had just selected.
- docs: voice is off until `/voice` is invoked — there is no always-on default any more. Documented in the persistence note, along with how to reinstate one and what that costs.

## v0.4.0

### Changed

- feat: `/voice on` and `/voice interview` now speak a one-line confirmation ("Okay. Voice mode activated.") via `mcp__tts__say`. v0.3.0 removed the activation handshake wholesale, which also removed any audible sign that the mode took — activation went completely silent and looked broken. The utterance is fire-and-forget: no "did you hear it?" gate, no `get_status` poll, no blocking. `/voice off` and `/voice status` stay silent; proof-of-audio still lives in `/tts-mcp:voice-selfcheck`.
- docs: the speaking playbook now states that spoken output is **always English**, regardless of the language the user writes in, and that the input language never selects a different voice. The playbook previously covered voice, pacing, and markup but left output language implicit, so a German prompt could drift the spoken line into German while the on-screen text stayed English.

## v0.3.1

- chore: opt this fork into auto-release via `release.allowFork` in `.maintainer.yaml`. `github-release-watcher` previously dropped forked repos during repo listing — upstream of the `.maintainer.yaml` trust gate — so this repo's `autoRelease: true` was never read and v0.3.0 had to be tagged by hand. Fixed in watcher v0.3.1 (`maintainer` v0.48.0 adds the `allowFork` field, `github-releaser-agent` v0.3.2 accepts it under strict config parsing); forks now reach the filter chain and release only with this explicit opt-in. This release is itself the end-to-end proof: it is the first tag on this repo cut automatically rather than by hand.

## v0.3.0

### Added

- Pluggable TTS engines. A new required `engine:` key in `config.yaml` selects the model family: `voxtral` (Mistral Voxtral 4B, 20 voices, 9 languages) or `qwen3` (Qwen3-TTS CustomVoice, 9 named speakers, 10 languages, free-text emotion control). `src/tts/engine.py` holds the `TTSEngine` protocol plus `VoxtralEngine` and `Qwen3Engine`, which encapsulate the two differences between the families: how voices are discovered, and how generation is invoked (`generate(voice=…)` versus `generate_custom_voice(speaker=…, language=…, instruct=…)`). The worker, normalization, and playback layers are untouched — both families stream, so nothing below the engine seam needed to change.
- `POST /say` and the MCP `say` tool accept an optional `instruct` field carrying a free-text emotion/style instruction (e.g. `"Very happy and excited."`). Supported by the `qwen3` engine; the `voxtral` engine fails the request rather than silently ignoring it, per the project's no-silent-fallback rule.
- `language:` config key, required by the `qwen3` engine and rejected by `voxtral`. Qwen3 declares 10 languages plus 2 dialects in its `config.json`, including German.
- `scripts/download-model.sh` offers the two Qwen3-TTS CustomVoice quantizations (8-bit ~3.1 GB, 4-bit ~1.8 GB) alongside the three Voxtral variants, and prints the matching `engine:` / `language:` / `default_voice:` lines to paste into `config.yaml`.
- `tests/test_engine.py` covers engine construction and config validation, Qwen3 speaker discovery from `config.json`, per-family generation dispatch, and cross-family model rejection.

### Changed

- Qwen3 speakers are read from `talker_config.spk_id` in the model's `config.json` rather than from a loaded model instance. This keeps voice discovery on the same pre-load, filesystem-based path the Voxtral engine already used, so server startup ordering is unchanged (the MLX model is still loaded lazily on the audio worker thread, since MLX GPU streams are thread-local).
- `discover_voices()` moved off `src/tts/config.py` onto the engines; `generate_chunks()`, `iter_stream_chunks()`, `streaming_chunk_iter()`, `audio_worker()`, and `audio_worker_from_model_id()` all take an engine as their first or second argument.
- Model-capability validation moved from an inline `hasattr(model, "generate")` check in `src/server.py` and `src/tts/worker.py` to `TTSEngine.validate_model()`, so a Qwen3 model is no longer rejected for lacking a Voxtral-style `generate`.
- fix: the `/voice` skill and `/tts-mcp:voice-selfcheck` command now name `ryan` (a Qwen3-TTS CustomVoice speaker) as the standing voice instead of `casual_male` (Voxtral). Voice names are engine-specific, so a Voxtral name is rejected with HTTP 400 once the server runs `engine: qwen3`; both docs now point at `get_voices` when a voice is refused.

### Removed

- `generate_speech(model_id, text, voice)` — an exported helper with no callers outside its own tests, which loaded a model per call and hardcoded the Voxtral call style. Removing it avoided plumbing an engine through dead code. This is a breaking change to the `src.tts` package API; the server and CLI never used it.

## v0.2.0

### Added

- `commands/voice-selfcheck.md` ships a `/tts-mcp:voice-selfcheck` slash command that speaks a test line, asks the user to confirm they heard it, and troubleshoots the audio path on failure (server reachability via `get_voices`, queue state via `get_status`, retry, restart). This is the extracted startup handshake, now invoked deliberately instead of on every activation. Named `voice-selfcheck` rather than `voice-test` because `test` is already taken twice in this repo — `make test` is pytest, and `test` is the required CI status check — so `voice-test` read like "run the repo's tests".

### Fixed

- The wheel shipped no code. `[tool.hatch.build.targets.wheel] packages` pointed at `src/mistral_text_to_spech/`, a leftover `bborbe/python-skeleton` stub whose only file was an unrendered `"""{{project_name}} package."""` placeholder — so the built wheel contained that empty package and none of `src/server.py`, `src/main.py`, or `src/tts/`. Deleted the stub and set `packages = ["src"]`, which matches how the code is actually imported (`src.tts`, `src.server`). Verified: `uv build --wheel` now produces a wheel containing all 12 modules. (`src` as a distribution package name is poor hygiene — the real fix is an `src/<package>/` layout with non-`src.` imports — but this makes the declaration truthful without a 46-reference rename.)
- The pytestarch architecture tests enforced nothing. `tests/architecture/conftest.py` built the graph over that same empty stub directory, and the single test consuming the fixture only asserted `evaluable is not None` — so the dependency existed to check that a graph over an empty package was non-null. Pointed it at `src/` and replaced the vacuous assertion with a real layering rule: no module under `src.tts` (the shared engine) may import `src.server` or `src.main` (its consumers), which the hand-rolled per-file `ast` tests don't cover since they only check `server` ↔ `main`. Confirmed the rule fails on an injected `import src.server` in `src/tts/config.py` (`AssertionError: "src.tts.config" imports "src.server"`), not merely that it passes.

- Bumped the transitive dependency tree in `mcp/` (`npm update`, lockfile-only — no `package.json` change), clearing 6 of 8 npm-audit findings: 2 high (`fast-uri`), 4 moderate (`hono`, `qs`, `ip-address`, `express-rate-limit`), 2 low (`esbuild`, `body-parser`). Verified with `npx tsc --noEmit` and an MCP `initialize` handshake against the relay. Supersedes Dependabot PRs #4–#9, which proposed the same bumps individually and would have needed six serial lockfile rebases.
- The two remaining advisories are `@hono/node-server <2.0.5` (path traversal in `serve-static` via encoded backslash) reached through `@modelcontextprotocol/sdk >=1.25.0`. Left unfixed deliberately: `npm audit fix --force` resolves it only by downgrading the SDK to 1.24.3 (breaking), and the advisory is Windows-specific `serve-static` behaviour while this relay is macOS-only stdio-to-localhost-HTTP and serves no static files.

### Changed

- Bumped the plugin version to `0.2.0` in both `.claude-plugin/plugin.json` and `.claude-plugin/marketplace.json`. The installed-plugin cache is keyed by that version (`~/.claude/plugins/cache/tts-mcp/tts-mcp/<version>/`), so leaving it at `0.1.0` meant `make update` kept serving the stale `0.1.0` tree — the merged `/voice` change never reached the local install, and the cached copy had no `commands/` directory at all. The release flow rewrites the CHANGELOG and tags but does not touch these two files, so the bump has to be explicit.

- `make check` now also runs `mcp-typecheck` (`npm ci && npx tsc --noEmit` in `mcp/`), and CI pins Node 22 via `actions/setup-node@v4` to support it. The required `test` status check ran `make precommit` — entirely Python (ruff/mypy/pyright/pytest) — so it was blind to every change under `mcp/`: the six Dependabot PRs touching the TypeScript relay all reported green without anything having compiled it. Verified the gate fails on a deliberate type error, not just that it passes.

- `/tts-mcp:voice on` and `interview` no longer run a startup selftest — they flip the mode and report it. The handshake cost a speak-and-confirm round-trip on every activation while the channel was healthy in practice; verification moved to the dedicated `/tts-mcp:voice-selfcheck` command, which `restart` now points at.

## v0.1.0

### Changed

- Documented the fork lineage: `LICENSE` now carries both copyright holders (© 2025 Florian Butow, © 2026 Benjamin Borbe) and the README notes this is an independently-maintained derivative of `florianbuetow/tts-mcp` (MIT).
- Collapsed the worker's parameter bloat into an `AudioSettings` frozen dataclass (sample rate, lead silence, normalization params, meter, streaming params). `audio_worker` / `audio_worker_from_model_id` / `streaming_chunk_iter` now take `(…, settings)` instead of 10–14 positional args; the CLI builds it from `CliConfig` and the server from `ServerState.audio_settings()`. No behaviour change.
- Split the `src/tts.py` god-module (~1300 LOC) into a `src/tts/` package with focused submodules — `text`, `config`, `protocols`, `generate`, `normalize`, `device` (CoreAudio HAL), `player` (sounddevice playback), `worker` — re-exporting the same public API from `__init__.py`, so `server.py`/`main.py` and their imports are unchanged. Behaviour is identical (no logic changes); the largest module is now ~360 LOC. Test mock targets were updated to patch the submodule where each dependency is used (`src.tts.player.sd`, `src.tts.generate.load`).
- Conformed the build tooling to the standard `bborbe/python-skeleton` layout: replaced the `justfile` with a `Makefile` (`+ Makefile.variables`, `Makefile.precommit`) exposing `sync` / `run` / `chat` / `download` / `format` / `lint` / `typecheck` / `check` / `test` / `precommit`. The toolchain is now lean — ruff, mypy, pyright, and pytest (including the `tests/architecture/` import-rule tests) — dropping semgrep, bandit, deptry, codespell, pip-audit, and pygount. This also resolved the dependency vulnerabilities: removing semgrep (which hard-pinned `click~=8.1.8` and `mcp==1.23.3`) let `click` float to a patched release and dropped the vulnerable `mcp` entirely, and `pillow` was bumped to 12.3.0 — cutting the locked dependency set from 152 to 84 packages.

### Added

- `.maintainer.yaml` opting into the maintainer-bot flow (`release.autoRelease: true`, `prReviewer.autoApprove: true`), matching the `bborbe/vault-cli` setup: the `github-releaser-agent` watcher now auto-cuts releases from the `## Unreleased` block and auto-approves PRs. De-bracketed the changelog's `## [Unreleased]` → `## Unreleased` so the bot and `/coding:commit` detect the block.
- Claude Code plugin packaging: `.claude-plugin/{plugin.json,marketplace.json}` expose this repo as an installable marketplace (`tts-mcp@tts-mcp`), and `skills/voice/SKILL.md` ships the `/voice` skill (session TTS toggle: `on` / `interview` / `off` / `status` / `restart`, plus the spoken-output playbook and TTS-server restart/troubleshooting steps) previously kept loose in `~/.claude/skills/voice`. Install with `/plugin marketplace add bborbe/tts-mcp` then `/plugin install tts-mcp@tts-mcp`.
- GitHub Actions CI (`.github/workflows/ci.yml`) running `make precommit` on push/PR to `main`/`master`, on a macOS Apple-Silicon runner (`mlx-audio` and `sounddevice` are macOS/arm64-only and imported at module load).

- Low-latency streaming playback within a single utterance, toggled by three new required `config.yaml` keys: `stream` (bool), `streaming_interval` (seconds of audio per chunk, e.g. `1.0`), and `streaming_warmup_seconds` (warm-up window for streaming loudness normalization, e.g. `2.0`). When `stream: true`, audio is written to the output device chunk-by-chunk as the model generates it (`model.generate(stream=True)`), so playback starts after the first chunk instead of after the whole utterance is generated and normalized — the previous behavior effectively buffered the entire WAV before any sound (measured: time-to-first-sound dropped from ~2.6s to ~0.4s on an 8s utterance). When `stream: false`, the prior buffered path with cross-utterance lookahead is used unchanged.
- Warm-up-window loudness normalization for streaming mode: whole-signal LUFS can't be measured before playback, so the first `streaming_warmup_seconds` of audio are buffered, a single boost-only, true-peak-capped gain is measured on that window (ITU-R BS.1770-4, same as the buffered path), and that gain is applied to every streamed chunk (later chunks hard-limited to the true-peak ceiling to avoid clipping). This restores loudness parity with the buffered path for quiet voices while keeping most of the latency win — instead of streamed audio playing many dB quieter than buffered. The gain computation is shared with the buffered path via the extracted `boost_gain` helper.
- Config file location is now resolved in precedence order: `$TTS_MCP_CONFIG` → `$XDG_CONFIG_HOME/tts-mcp/config.yaml` (defaults to `~/.config/tts-mcp/config.yaml`) → `./config.yaml` (project-root fallback). Both the Python server/CLI and the TypeScript MCP relay honor the same order, so machine-local config can live outside the repo. `model:`/`models_dir:`/data paths stay relative to the working directory, not the config file.

### Changed

- Handle default-output-device switches by restarting the whole process (via a background watcher that polls `kAudioHardwarePropertyDefaultOutputDevice` and, on a sustained change from the boot device, exits so launchd `KeepAlive` respawns a fresh process with a clean CoreAudio HAL) instead of re-initializing PortAudio in place. The warm stream is no longer re-queried and reopened per utterance: the HAL reports transient/aggregate device ids mid-playback that flip back within milliseconds, and reopening on them tore down and rebuilt the PortAudio stream every utterance — the repeated in-process re-init degraded the HAL and produced distorted playback. The watcher compares against the boot device only, so those transient blips are ignored and only a real sustained switch triggers a restart.
- Keep one output stream warm across utterances and re-initialize PortAudio only when the default output device actually changes, detected by reading `kAudioHardwarePropertyDefaultOutputDevice` from the CoreAudio HAL via ctypes (a live signal that does not require tearing PortAudio down). This replaces the previous per-utterance `sd._terminate()/_initialize()`, which degraded the CoreAudio HAL over time and produced distorted playback after the server had been running a while, while still following a live switch between two connected devices without a restart.
- Raised default `lead_silence_ms` from 200 to 400 to absorb Bluetooth link-up latency on the first utterance after a stream open.

### Fixed

- Fixed CLI playback failure on current MLX by loading models inside worker threads.
- Fixed server TTS failure by loading the model inside the audio worker thread.
- Fixed playback failing with CoreAudio error -10851 after switching the default output device: the audio player now re-enumerates PortAudio devices on each stream open, so a long-running server recovers on the next utterance instead of requiring a restart.
- Fixed silent playback after switching the default output between two *connected* devices (e.g. AirPods → wired headset): the previous warm stream stayed bound to the old device with no write error to trigger a reopen. Opening a fresh stream per utterance now routes to the current default without a restart.

## 2026-06-13

### Security

- Updated dependencies to resolve security vulnerabilities.

## 2026-06-12

### Changed

- Enabled WAV file output by default (`save_wav: true`).

## 2026-04-13

### Changed

- Renamed `just run` to `just chat` across justfile, README, and CLAUDE.md
- Interactive chat now requires pressing Enter twice to submit text, allowing multi-line input
- Interactive chat now requires pressing ESC twice to quit instead of once
- Empty enter no longer quits the interactive chat
- Improved `clean_text` input sanitization: tabs replaced with spaces, consecutive spaces and newlines collapsed independently without merging different whitespace types

### Added

- Utterance-level loudness normalization using ITU-R BS.1770-4 integrated LUFS measurement via `pyloudnorm`. Boost-only and asymmetric: quiet voices are lifted toward `target_lufs`, loud voices are left unchanged. Gain is capped by the 4x-oversampled true-peak measured with `scipy.signal.resample_poly` so the configured `true_peak_ceiling_db` is never exceeded. Controlled by four new `config.yaml` keys: `normalize_audio`, `target_lufs`, `true_peak_ceiling_db`, `min_duration_seconds`. A single `pyloudnorm.Meter` is constructed once per worker startup and reused for every utterance.
- Type stubs for `pyloudnorm` and `scipy.signal` under `stubs/` to satisfy pyright strict mode
- TTS engine core with streaming audio generation, playback, and WAV file saving using Voxtral models via mlx-audio
- Interactive CLI frontend with voice/model selection, raw terminal input, and background audio worker
- FastAPI TTS server with queued sequential playback, message status tracking, and automatic status eviction
- MCP server bridge for AI agent integration via Model Context Protocol
- `save_wav` config parameter to toggle WAV file saving on/off without impacting playback
- Interactive model download script with support for 4-bit, 6-bit, and bf16 quantizations
- `just download` target for manual model downloads; `just init` auto-triggers download when no model exists
- Justfile with build, run, serve, stop, status, and comprehensive CI recipes
- Unit tests and architecture import rule tests with 80% coverage threshold
- Load testing utility script for server benchmarking
- Application config with linter rules, static analysis (ruff, mypy, pyright, bandit, semgrep, deptry, codespell), and security scanning
- Type stubs for mlx_audio and sounddevice
- Project documentation (README, CLAUDE.md, QUICKSTART)
- MIT license, gitignore, and data directory scaffold

[Unreleased]: https://github.com/florianbuetow/tts-mcp/commits/main
