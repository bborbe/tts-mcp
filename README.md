# mistral-text-to-spech

> [!IMPORTANT]
> **Retired.** This server is superseded by **[bborbe/tts](https://github.com/bborbe/tts)**, an independent implementation in Rust with the same REST and MCP interface for Qwen3-TTS. The server code here gets no more features or fixes. Voxtral is available only here.
>
> The Claude Code plugin (`/tts-mcp:on`, `/tts-mcp:off`, …) still lives in this repository and works with the new server.

![Made with AI](https://img.shields.io/badge/Made%20with-AI-333333?labelColor=f00) ![Verified by Humans](https://img.shields.io/badge/Verified%20by-Humans-333333?labelColor=brightgreen)

Local text-to-speech on Apple Silicon via MLX, with real-time streaming playback. Two model families are supported and selected by config: Mistral's **Voxtral 4B** and **Qwen3-TTS CustomVoice**. Offers both an interactive CLI and a FastAPI server with an MCP bridge for AI agent integration.

### Features

| Feature | Description |
|---------|-------------|
| Streaming Playback | Plays each utterance as it generates (chunk-by-chunk) for low latency; a buffered mode with cross-message lookahead and loudness normalization is also available |
| Interactive CLI | Terminal interface with model/voice selection, ESC to quit, and backspace support |
| REST API Server | FastAPI server with queued sequential playback and message status tracking |
| Skippable Playback | `POST /cancel` (or `scripts/tts-skip`, bindable to a hotkey) stops the current utterance in ~100ms and starts the next queued one |
| MCP Server | Ready-to-use MCP bridge for Claude Code and Claude Desktop integration |
| Pluggable Engines | `engine: voxtral` or `engine: qwen3` in config.yaml selects the model family; both stream. Declare several via `engines:` and pick one per request — models load lazily, so unused engines cost nothing |
| Multi-Voice | Voxtral: 20 voices across 9 languages. Qwen3: 9 named speakers across 10 languages |
| Emotion Control | Qwen3 accepts a free-text `instruct` per request (e.g. "Very happy and excited.") |
| Multi-Model | Voxtral 4B in 4-bit / 6-bit / bf16; Qwen3-TTS 1.7B CustomVoice in 4-bit / 8-bit |

Under the hood, the project uses [mlx-audio](https://github.com/Blaizzy/mlx-audio) for model loading and inference on Apple Silicon, [sounddevice](https://python-sounddevice.readthedocs.io/) for real-time audio output, and [FastAPI](https://fastapi.tiangolo.com/) for the HTTP server. The MCP endpoint is served by the FastAPI server itself at `/mcp`, using the [Model Context Protocol Python SDK](https://github.com/modelcontextprotocol/python-sdk).

## Design Principles

All configuration is explicit — no hardcoded defaults, no silent fallbacks. If a required value is missing from `config.yaml`, the application fails immediately with a clear error message. Audio files are saved to `data/output/` as WAV files with timestamps. A background worker thread owns audio generation and playback: in streaming mode (`stream: true`) it plays each utterance chunk-by-chunk as it is generated for low latency; in buffered mode (`stream: false`) it generates and loudness-normalizes the full utterance before playback, generating the next queued request while the current one plays to eliminate gaps between messages.

## Architecture

There are two independent entry paths into the system. The interactive CLI (`src/main.py`) resolves the model and voice, then starts a worker that loads the model and runs generation on the same thread. The FastAPI server (`src/server.py`) loads the model once at startup and serializes all requests through a work queue and a background audio worker (streaming or buffered per the `stream` setting). AI agents reach the server's own MCP endpoint at `/mcp` (StreamableHTTP), which every session shares; any plain HTTP client can call the REST API directly. In both paths, inference runs on the Apple Silicon GPU via MLX (Metal), with the Voxtral model weights held in unified memory.

```text
┌───────────────────────────┐  ┌───────────────────────────┐  ┌───────────────────────────┐
│         AI Agent          │  │        HTTP Client        │  │       Terminal User       │
│   Claude Code / Desktop   │  │      curl / scripts       │  │         make chat         │
└─────────────┬─────────────┘  └─────────────┬─────────────┘  └─────────────┬─────────────┘
              │ MCP (HTTP, /mcp)             │ HTTP                         │
              │                              │                              ▼
              │                              │                ┌───────────────────────────┐
              │                              │                │     CLI · src/main.py     │
              │                              │                │     interactive chat      │
              │                              │                │  model & voice selection  │
              │                              │                │  queue text to worker     │
              │                              │                └─────────────┬─────────────┘
              │                              │                              │ model path + text
              ▼                              ▼                              │
┌─────────────┬──────────────────────────────┬───────────────┐              │
│               FastAPI Server · src/server.py               │              │
│                                                            │              │
│  REST API   POST /say · GET /voices · GET /status/{id}     │              │
│             GET /health                                    │              │
│      │                                                     │              │
│      ▼                                                     │              │
│  work queue ───▶ audio worker thread (streaming / lookahead)│              │
└─────────────────────────────────────────────────┬──────────┘              │
                                                  │                         │
                                                  ▼                         ▼
┌──────────────────────┐            ┌─────────────┬─────────────────────────┬──────────────┐
│  Apple Silicon GPU   │            │            Shared TTS Engine · src/tts.py            │
│    Metal via MLX     │            │                                                      │
│                      │◀── text ───│   worker-thread generation                           │
│ Voxtral 4B TTS model │── audio ──▶│   CLI worker loads model before generate             │
│ 4-bit / 6-bit / bf16 │            │             │                                        │
│    unified memory    │            │             ▼                                        │
│                      │            │   loudness normalization (pyloudnorm · BS.1770-4)    │
└──────────────────────┘            │             │                                        │
                                    │             ├────────────────────────┐               │
                                    │             ▼                        ▼               │
                                    │   playback (sounddevice)        WAV writer           │
                                    └─────────────┬────────────────────────┬───────────────┘
                                                  │                        │
                                                  ▼                        ▼
                                            ┌──────────┐         ┌───────────────────┐
                                            │ Speakers │         │ data/output/*.wav │
                                            └──────────┘         └───────────────────┘
```

## Prerequisites

- **Apple Silicon Mac** — MLX requires Apple Silicon (M1/M2/M3/M4)
- **Python 3.12+**
- **uv** — Python package manager ([install](https://docs.astral.sh/uv/getting-started/installation/))
- **make** — preinstalled with the Xcode Command Line Tools

## Project Structure

```
.
├── src/                    # Application source code
│   ├── main.py             # CLI frontend
│   ├── server.py           # FastAPI TTS server
│   └── tts/                # Shared TTS engine package
│       ├── config.py       # Config resolution, model discovery, output paths
│       ├── device.py       # CoreAudio default-device watcher
│       ├── engine.py       # Pluggable engines (voxtral / qwen3)
│       ├── generate.py     # Buffered + streaming chunk generation
│       ├── normalize.py    # BS.1770-4 loudness normalization
│       ├── player.py       # Serial audio playback + WAV writing
│       ├── protocols.py    # Typing protocols for models and streams
│       ├── text.py         # Text cleaning / punctuation simplification
│       └── worker.py       # Background generation-and-playback loops
├── tests/                  # Unit tests
│   ├── test_engine.py
│   ├── test_main.py
│   ├── test_server.py
│   ├── test_tts.py
│   └── architecture/       # Architecture import rule tests
├── scripts/                # Utility scripts
│   ├── claude-session-headers  # headersHelper: session id header for /mcp
│   ├── download-model.sh   # Interactive model downloader
│   ├── test-concurrent-say.py  # Concurrent /say load test
│   └── tts-skip, tts-pause, tts-resume  # Playback control from the shell
├── data/
│   └── output/             # Generated WAV files
├── config.yaml             # Local configuration (gitignored)
├── Makefile                # Build/dev targets (+ Makefile.variables, Makefile.precommit)
└── pyproject.toml          # Project metadata and dependencies
```

## Setup

```bash
make sync
```

Installs all dependencies via `uv sync --all-extras`.

### Download a Model

```bash
make download
```

Presents three Voxtral 4B variants to choose from:

| Model | Size | Speed |
|-------|------|-------|
| `Voxtral-4B-TTS-2603-mlx-4bit` | ~2.5 GB | Fastest (RTF <1.0x) |
| `Voxtral-4B-TTS-2603-mlx-6bit` | ~3.5 GB | Balanced (RTF ~1.1x) |
| `Voxtral-4B-TTS-2603-mlx-bf16` | ~8.0 GB | Highest quality (RTF ~6.3x) |

After downloading, update `config.yaml` with the model path.

### Getting Started

1. Run `make sync` — installs all dependencies
2. Run `make download` — downloads a Voxtral model
3. Create `config.yaml` with the model path and server settings (see Configuration below)
4. Run `make run` — starts the TTS server
5. Send requests via the API, CLI, or MCP bridge

## Configuration

Configuration lives in a `config.yaml` file, resolved in this precedence order:

1. `$TTS_MCP_CONFIG` — explicit path override
2. `$XDG_CONFIG_HOME/tts-mcp/config.yaml` — defaults to `~/.config/tts-mcp/config.yaml`
3. `./config.yaml` — project root (fallback)

Keeping machine-local config at `~/.config/tts-mcp/config.yaml` keeps it out of the repo working tree. The server and the CLI use the same order. Note: `model:`, `models_dir:`, and data paths inside the file are resolved relative to the **process working directory**, not the config file's location. Example: 

```yaml
engine: voxtral
model: /path/to/Voxtral-4B-TTS-2603-mlx-6bit
models_dir: /path/to/models
sample_rate: 24000
default_voice: casual_female
save_wav: true
simplify_punctuation: false
stream: true
streaming_interval: 1.0
streaming_warmup_seconds: 2.0
normalize_audio: true
target_lufs: -20.0
true_peak_ceiling_db: -1.0
min_duration_seconds: 0.5
speed: 1.0
host: 0.0.0.0
port: 12000
```

| Key | Description |
|-----|-------------|
| `engine` | **Required** in the single-engine form. Model family: `voxtral` or `qwen3`. No default — a missing value is an error. Mutually exclusive with `engines` |
| `language` | Required by `qwen3` (e.g. `English`, `German`); rejected by `voxtral`. Validated at startup against the model's `codec_language_id` — an unknown value is an error rather than a silent fallback to no language conditioning. `auto` is accepted and deliberately disables conditioning |
| `temperature` | Optional `qwen3` sampling temperature, greater than 0 and at most 2 (the model default is `0.9`). Omit it to keep the model's own default. Lower values make the draw less degenerate at the cost of expressiveness |
| `seed` | Optional `qwen3` RNG seed, a non-negative integer. Omit it for an unseeded draw; set it to make generation reproducible (the same text and seed produce identical audio) |
| `model` | Path to the downloaded MLX model directory |
| `engines` | Alternative to `engine`/`model`/`language`: declare several engines and pick one per request (see below) |
| `default_engine` | Engine used by requests that name none. Required when `engines` declares more than one |
| `models_dir` | Base directory containing model subdirectories (for CLI model selection) |
| `sample_rate` | Audio sample rate in Hz (24000 for Voxtral) |
| `default_voice` | Default voice for server requests without a voice override |
| `allowed_voices` | Per-engine (`engines.<kind>.allowed_voices`) list of voices this engine permits. Omit it, or leave it empty, to keep every voice the engine offers reachable. See [Restricting which voices are reachable](#restricting-which-voices-are-reachable) |
| `save_wav` | Save generated audio to WAV files in `data/output/` (`true` or `false`) |
| `simplify_punctuation` | Strip commas, replace other marks with periods for cleaner speech |
| `stream` | Stream playback within each utterance for low latency (`true` or `false`) — see below |
| `streaming_interval` | Approximate seconds of audio per streamed chunk when `stream` is enabled (e.g. `1.0`) |
| `streaming_warmup_seconds` | Warm-up window (seconds) buffered to measure the streaming loudness gain when `stream` and `normalize_audio` are both on (e.g. `2.0`) |
| `normalize_audio` | Enable boost-only LUFS loudness normalization (`true` or `false`); applied per-utterance when buffered, via a warm-up window when streaming |
| `target_lufs` | Target integrated loudness in LUFS when `normalize_audio` is enabled (e.g. `-20.0` for podcast mid) |
| `true_peak_ceiling_db` | Maximum allowed true peak in dBFS after gain is applied (e.g. `-1.0`); measured via 4x oversampling |
| `min_duration_seconds` | Utterances shorter than this are passed through unchanged (LUFS gating needs ~0.4s) |
| `speed` | Playback speed (optional, default `1.0`). Other values are applied by a pitch-preserving time-stretch — see below |
| `host` | Server listen address |
| `port` | Server listen port |

### Multiple engines

The `engine:`/`model:`/`language:` keys above declare exactly one engine. To make both families available and let each
request pick, replace them with an `engines:` mapping:

```yaml
default_engine: qwen3
engines:
  qwen3:
    model: /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit
    language: English
    default_voice: ryan
    allowed_voices: [ryan]
    temperature: 0.6
    seed: 42
  voxtral:
    model: /path/to/Voxtral-4B-TTS-2603-mlx-6bit
    default_voice: casual_male
    allowed_voices: [casual_male]
sample_rate: 24000   # global — every engine must agree
# ... remaining audio keys unchanged
```

Callers then pass `engine` to `POST /say` (or the `say` MCP tool). Omitting it uses `default_engine`, so existing
callers are unaffected. There is no inference from the voice name: a voice must belong to the engine named in the
request, and `GET /voices` groups voices per engine so you can see which is which.

`temperature` and `seed` are per-engine too. Both are optional and both are omitted from the model call when unset, so
an unconfigured engine samples exactly as it did before. Set `seed` to make a run reproducible — useful for
reproducing a garbled utterance and checking whether a different `temperature` fixes it.

**Models load lazily.** Only `default_engine` is loaded at startup. Another engine's model is loaded the first time a
request asks for it — so if every caller uses the default, exactly one model is ever resident. That first request waits
on the load (~15-20s) and reports `status: loading` until audio starts; later requests are immediate.

Consequences worth knowing:

- **Memory is the cost of caching.** Each resident model is several GB of unified memory, and nothing is ever evicted.
  Declaring N engines can cost N models of RAM if all of them get used. Restart the server to reclaim.
- **A slow load blocks the queue.** One worker thread serves everything, so a request that triggers a load delays
  anything queued behind it.
- **`sample_rate` is global.** The output stream and loudness meter are built once, so a per-engine `sample_rate` is
  accepted only if it equals the global one; anything else is rejected at startup rather than silently pitch-shifting.
- **A missing non-default model does not break the server.** It is logged, reported as `available: false` by
  `GET /voices`, and rejected with a 400 by `/say`. Only the default engine hard-fails at startup.
- **A failed load is not retried.** The error is cached and returned immediately to later requests; recovery is a
  server restart.

The flat single-engine form keeps working unchanged — declaring both forms at once is an error rather than one
silently winning.

### Restricting which voices are reachable

Every voice an engine can synthesise is reachable by default. To pin an engine to the voices you actually want,
declare `allowed_voices` in its block:

```yaml
engines:
  qwen3:
    model: /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit
    language: English
    default_voice: ryan
    allowed_voices: [ryan]
  voxtral:
    model: /path/to/Voxtral-4B-TTS-2603-mlx-6bit
    default_voice: casual_male
    allowed_voices: [casual_male]
```

A request naming a voice **outside** the list is not rejected — it is synthesised with the list's first entry, and the
substitution is logged at error level. `GET /state` and `GET /status` report the voice actually used, so a caller can
always see what was spoken. A request naming an allowed voice is synthesised unchanged.

The list is per engine because voice names are: `ryan` exists only on `qwen3`, `casual_male` only on `voxtral`. Naming
`ryan` on `voxtral` is a different voice, not a shorter spelling of one.

Notes:

- **Omitting the key is not a denial.** An engine with no `allowed_voices` keeps every voice it offers reachable, so
  existing configs behave exactly as before. An empty list (`allowed_voices: []`) means the same thing — restricting is
  always opt-in.
- **An entry the engine cannot synthesise fails at startup**, not at request time — otherwise the substitution would
  pick a voice that does not exist and the caller would get a 400 from a config that looked valid.
- **The list is enforced server-side, in the `say` path** — the one choke point the MCP endpoint, the CLI and a bare
  `curl` all pass through. Guarding the MCP tool alone would leave a direct POST unrestricted.
- **Changes need a restart.** The list is read once at startup; there is no hot reload.
- **A top-level `allowed_voices` is rejected** — the key is per engine, so the flat `engine:`/`model:` form cannot carry
  one. Declaring it there is an error rather than a silently ignored key.

This substitution is a deliberate, scoped carve-out from this repo's *"fail fast — never swallow errors / never silently
fall back to a default"* rule (`CLAUDE.md`). It is not silent — every substitution is logged — and everything else on the
`/say` path still fails fast: an unknown engine, an unavailable engine, and a voice belonging to no engine all keep
raising 400.

### Streaming playback

With `stream: true` (the default), each utterance is played **as it is generated**: the model emits audio in chunks of roughly `streaming_interval` seconds, and each chunk is written to the output device as soon as it is decoded. Playback therefore starts after the first chunk instead of after the whole utterance has been generated, cutting the time-to-first-sound from the full generation time to a fraction of a second.

With `stream: false`, the server/CLI use the buffered path instead: the full utterance is generated (and loudness-normalized) before playback begins, while the next queued message is generated in the background so there is no gap between consecutive messages.

Trade-off: loudness normalization needs the whole signal and is therefore **not applied in streaming mode**. Choose `stream: true` for responsiveness (interactive/agent use) and `stream: false` when consistent normalized loudness across voices matters more than latency.

### Loudness normalization

Different Voxtral voices produce audio at significantly different average levels. Enable `normalize_audio` to apply
utterance-level loudness normalization following ITU-R BS.1770-4 (the EBU R128 standard used in broadcast):

- The integrated loudness of each utterance is measured in LUFS using [`pyloudnorm`](https://github.com/csteinmetz1/pyloudnorm).
- If the measurement is below `target_lufs`, a single scalar gain is applied to lift the utterance toward the target.
- If the measurement is at or above the target, the audio is passed through unchanged — normalization is **boost-only
  and never attenuates**, so already-loud voices are preserved exactly.
- Before applying gain, the 4x-oversampled true peak is measured via `scipy.signal.resample_poly`. The gain is capped
  so the resulting true peak stays at or below `true_peak_ceiling_db`, preventing inter-sample clipping.
- Utterances shorter than `min_duration_seconds` and fully silent utterances are passed through unchanged.
- The same normalized audio is used for both speaker playback and the saved WAV file, so there is no drift between
  what you hear and what is written to disk.

### Playback speed

Set `speed` to play utterances faster or slower than they were generated. The key is optional: without it the audio
plays exactly as generated, so an existing config is unaffected.

```yaml
speed: 1.5   # 1.5x faster
```

Speed is applied by a **pitch-preserving time-stretch** (WSOLA, in `src/tts/timestretch.py`), not by resampling. That
distinction is the point: resampling to 1.5x also raises the pitch by 1.5x, which turns a voice into a chipmunk. The
time-stretch rebuilds the waveform from overlapping frames and searches each frame for the position that best
continues the audio already emitted, so the duration changes and the pitch does not.

- **Range:** `0.25` to `4.0`. Outside it the output degenerates into audible repetition or skipping, so an
  out-of-range value is rejected at startup rather than played. Quality is best between `0.5` and `2.0`.
- **Both playback modes work.** The streaming path feeds chunks through the stretcher as they are generated and keeps
  its low latency, at the cost of a small algorithmic delay — one frame plus the search radius, ~50ms at the default
  settings. The buffered path stretches the finished utterance in one pass.
- **The saved WAV matches what you hear** — the file is written from the stretched audio, not the original.
- **A value of exactly `1.0` bypasses the stretcher entirely**, so an unused setting costs nothing.
- `speed` does not change the streaming/normalization trade-off above; the two remain independent.

### Ducking other audio

While the voice speaks, every other app (music, video, a browser tab) can be lowered to a fixed level and brought
back afterwards. The voice itself is never touched.

```yaml
duck:
  enabled: true
  socket: ~/Library/Application Support/tts-mcp/duck.sock
  level: 0.25      # gain for other apps while speaking, 0.0-1.0
  fade_down_ms: 100  # attack: how fast other audio drops, 0 = step, max 5000
  fade_up_ms: 500    # release: how gently it returns, max 5000
  hold_ms: 1000      # how long the duck outlives an utterance, max 60000
```

The ducking is done by a small Swift helper, `TTSDuck.app`, using a CoreAudio process tap. It has to be a separate,
code-signed app started by launchd: a tap needs the macOS audio-capture permission, which is only granted to an app
bundle, and a process spawned by the server would inherit the server's identity and get silence.

```bash
make duck-helper-agent          # build, install ~/Applications/TTSDuck.app, load launchd agent com.github.bborbe.tts-mcp.duck
make duck-helper-agent-remove   # stop and remove both
```

The first duck raises the macOS audio-capture prompt; allow it. The helper is ad-hoc signed, so a rebuild changes its
signature and macOS asks again.

Behaviour worth knowing:

- **Back-to-back messages stay ducked.** The release is deferred by `hold_ms`; a new message inside that window
  keeps the music down instead of letting it rise between sentences. Set it above the gap while the next message
  generates.
- **Pausing releases the duck immediately.** The `hold_ms` deferral is skipped, so other audio returns while the
  voice is paused instead of staying down for the whole pause, and resuming ducks it again. Cancelling out of a
  pause leaves the audio up rather than re-ducking a voice that is about to stop.
- **Nothing gets stranded.** If the helper dies, the tap dies with it and audio returns. If the server dies while
  ducked, the helper notices the server's pid is gone and releases within a second.
- **Best-effort.** With no helper running, speech plays at full music volume and one warning is logged.

Check the helper's state directly:

```bash
printf status | nc -U "$HOME/Library/Application Support/tts-mcp/duck.sock"
# reading=1 gain=0.250 target=0.250 ... excluded=<helper>,<server> device=...
```

## Usage

| Command | Description |
|---------|-------------|
| `make chat` | Start the interactive CLI |
| `make run` | Start the FastAPI TTS server (foreground) |

### CLI

```bash
make chat
```

Prompts for model and voice selection, then enters an interactive loop. Type text and press Enter twice to submit. Press ESC twice to quit.

For one-shot usage:

```bash
uv run -m src.main "Hello world" --voice casual_female
```

### Server

```bash
make run
```

Starts a FastAPI server with queued playback. The server loads the model once at startup and processes requests sequentially through a background worker.

## API

FastAPI auto-generates interactive docs at `/docs` (Swagger) and `/redoc` (ReDoc) when the server is running.

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web UI: message history + sender + pause/resume/skip(-all) controls |
| GET | `/health` | Liveness check |
| GET | `/voices` | List available voices and default voice, plus per-engine grouping and load state |
| POST | `/say` | Queue text for synthesis and playback (returns message ID) |
| POST | `/cancel` | Stop the utterance that is playing (and optionally drop the queue behind it) |
| POST | `/pause` | Pause the utterance that is playing; resume later with `/resume` |
| POST | `/resume` | Continue a paused utterance from exactly where it stopped |
| GET | `/state` | What is playing/paused now, recent message history (with sender), queue depth |
| GET | `/status/{message_id}` | Check status of a queued/loading/playing/paused/completed message |

### POST /say

```json
{
  "text": "Hello, this is a test.",
  "voice": "casual_female",
  "instruct": "Very happy and excited.",
  "engine": "qwen3",
  "sender": "voice-anying"
}
```

`engine` is optional and defaults to `default_engine`. The voice must belong to that engine — there is no inference
from the voice name. The first request for an engine whose model is not yet resident waits on the load and reports
`status: loading` until audio starts.

`instruct` is optional and only accepted by the `qwen3` engine; pairing it with another engine is rejected with a 400
at request time rather than failing later inside the worker.

`sender` is optional and names the session that produced the message (e.g. the Claude session tag). It is stored with
the message and shown in the web UI and `/state`, so it is clear which session said what when several sessions
interleave. A direct HTTP client controls this value. The MCP `say` tool does not use yours unchanged — it resolves
the calling Claude Code session's own name and uses that, keeping your value only as a fallback for a session it cannot
resolve (see [Attribution](#attribution) below).

Returns `202 Accepted` with a message ID and queue position. Audio plays through the server's speakers.

### POST /cancel

```json
{
  "message_id": "msg_20260813_120000_001",
  "all": false
}
```

Every field is optional. An empty body (or no body at all) stops whatever is playing right now, and the next queued
message starts immediately. `message_id` targets one message — if it has not started yet it is dropped without ever
being synthesized, so no model time is spent on it. `all` stops the current message and drops every message queued
behind it.

Returns the cancelled message IDs and how many requests are still queued. Cancelling nothing is not an error:
`{"cancelled": [], "queued": 0}` simply means there was nothing left to stop. An unknown `message_id` is a 404.

Playback stops within about 100 ms — the audio already handed to CoreAudio still plays out. A cancelled message saves
no WAV file, because the recording would hold audio nobody heard.

```bash
scripts/tts-skip          # stop the current utterance (also: make skip)
scripts/tts-skip --all    # stop it and drop the queue behind it
```

`scripts/tts-skip` is a dependency-free curl wrapper meant for a global hotkey (Raycast, macOS Shortcuts, skhd), so a
long utterance can be skipped without waiting for an AI agent to be idle enough to call the MCP tool.

### POST /pause and POST /resume

Both take an optional `message_id`; an empty body targets what is playing/paused right now.

```bash
curl -X POST http://127.0.0.1:12000/pause    -H 'Content-Type: application/json' -d '{}'
curl -X POST http://127.0.0.1:12000/resume   -H 'Content-Type: application/json' -d '{}'
```

`/pause` holds the current utterance where it is; playback stops within ~100ms (between write slices) and resumes from
the exact same point on `/resume`. A paused message is still cancellable — pause never blocks cancel. Pausing or
resuming nothing is not an error: `{"paused": [], "queued": 0}` simply means there was nothing to act on. An unknown
`message_id` is a 404.

```bash
scripts/tts-pause     # pause the current utterance (also: make pause)
scripts/tts-resume    # resume it (also: make resume)
```

### GET /state

Returns what is playing or paused right now, the recent message history (most recent first, with `sender`), and the
queue depth — the data behind the web UI and the menu bar:

```json
{
  "current": {"message_id": "msg_...", "status": "playing", "text": "...", "sender": "voice-anying"},
  "recent": [{"message_id": "msg_...", "status": "completed", "text": "...", "sender": "voice-anying"}],
  "queued": 2
}
```

`current` is null when idle. `recent` holds up to 25 finished messages (most recent first) and expires with the
24-hour status TTL.

### Web UI

Serving `GET /` on the server is a small self-contained page that polls `/state` every 2s and shows the current
status, the message history with senders, and the transport controls — Pause/Resume, Skip (stop what is playing),
and **Skip all** (stop what is playing and drop everything queued behind it). The controls sit at the top of the
status card so they stay reachable under a long message. Open it at `http://127.0.0.1:12000/`.

### Message History Persistence

The message-status history is written to `data/history.json` on every status transition (atomic temp-file write)
and restored at startup, so a server restart — launchd KeepAlive, device-switch auto-restart, crash — loses nothing
the server already knew. Anything that was mid-flight (queued/loading/playing/paused) when the server stopped is
demoted to `cancelled` on load, because its work item lived only in the in-memory queue and can never play now. The
persisted history is bounded by the same `STATUS_TTL_SECONDS` eviction as the in-memory one.

### Message Lifecycle

`queued` -> `playing` -> `completed` (with audio file path) or `error` (with error details). A message stopped through
`/cancel` ends as `cancelled` instead, from either `queued` (never synthesized) or `playing` (stopped mid-utterance).
A message paused through `/pause` goes `playing` -> `paused` and back to `playing` on `/resume`; a cancel while paused
still ends it as `cancelled`. Finished statuses expire after 1 hour.

## MCP Server

The FastAPI server serves MCP itself at `/mcp` over StreamableHTTP, so every Claude Code session shares the one
endpoint instead of spawning a relay process of its own. Each tool calls the same function as its HTTP route, so a tool
returns exactly what its route returns. It exposes six tools:

| Tool | Description |
|------|-------------|
| `say` | Queue text for speech synthesis with a specified voice (optional `instruct` on qwen3; `sender` is a fallback label — the session name normally wins) |
| `cancel` | Stop the utterance that is playing, one named message, or the whole queue |
| `pause` | Pause the utterance that is playing; resume from the same point with `resume` |
| `resume` | Continue a paused utterance from exactly where it stopped |
| `get_voices` | List all available voices |
| `get_status` | Check status of a speech request by message ID |

### Attribution

Every `say` is labelled with the name of the Claude Code session that made the call. The server reads the session id
from the request's `X-Claude-Code-Session-Id` header and resolves it against the registry Claude Code keeps in
`~/.claude/sessions/*.json`, matching each entry's `sessionId` and taking its `name`. It re-reads on every call, so the
label follows `/rename`. The tool's own `sender` argument is a fallback, used only when the header is absent or names
no registry entry.

Claude Code does not send that header by itself. The config's `headersHelper` supplies it:
`scripts/claude-session-headers` runs once per connection as a child of the session's `claude` process, walks up to that
process, reads its `sessionId` from the registry and prints `{"X-Claude-Code-Session-Id": "<id>"}`. Without the helper
every session's `say` is unattributed unless the caller passes `sender`.

Resolution is best-effort: it never fails a `say`. A miss is logged at warning level and the utterance is spoken
regardless.

### Usage with Claude Code

Point the MCP configuration at the running server — no install step and no per-session process:

```json
{
  "mcpServers": {
    "tts": {
      "type": "http",
      "url": "http://127.0.0.1:12000/mcp",
      "headersHelper": "/path/to/tts-mcp/scripts/claude-session-headers"
    }
  }
}
```

Use `127.0.0.1` or `localhost`: the endpoint keeps the MCP SDK's DNS-rebinding protection, which refuses any other
`Host`. The port is the server's `port` from `config.yaml`.

## Development

Build tooling follows the standard `bborbe/python-skeleton` layout: a `Makefile` that includes `Makefile.variables` and `Makefile.precommit`. The toolchain is intentionally lean — ruff (format + lint), mypy + pyright (type checking), and pytest (including `tests/architecture/` import-rule tests via pytestarch).

| Command | Description |
|---------|-------------|
| `make format` | Auto-format and auto-fix with ruff |
| `make lint` | Check with ruff (read-only) |
| `make typecheck` | Type-check with mypy + pyright |
| `make check` | Run lint + typecheck |
| `make test` | Run the test suite (incl. architecture tests) |
| `make precommit` | Full gate: `sync format test check` — what CI runs |

### CI

`.github/workflows/ci.yml` runs `make precommit` on push and PR to `main`/`master`. It uses a **macOS Apple-Silicon runner** because `mlx-audio` (MLX/Metal) and `sounddevice` (PortAudio) are macOS/arm64-only and are imported at module load.

## AI-Assisted Development

This project includes a [CLAUDE.md](CLAUDE.md) file with development rules for AI coding assistants.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for a full list of changes.

## Resources

- [mlx-audio](https://github.com/Blaizzy/mlx-audio) — MLX-based audio models for Apple Silicon
- [Voxtral](https://mistral.ai/news/voxtral) — Mistral's text-to-speech model
- [Model Context Protocol](https://modelcontextprotocol.io/) — Open protocol for AI tool integration
- [FastAPI](https://fastapi.tiangolo.com/) — Modern Python web framework

## License

This project is a derivative of [florianbuetow/tts-mcp](https://github.com/florianbuetow/tts-mcp), maintained independently by [bborbe/tts-mcp](https://github.com/bborbe/tts-mcp). Licensed under the MIT License (© 2025 Florian Butow, © 2026 Benjamin Borbe). See [LICENSE](LICENSE) for details.
