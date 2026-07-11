# Gemini Live API Test & Eval Harness

**Project:** Presenter Prep — Task 1
**Status:** Phase 1 (multimodal Live API test harness) implemented and active.
Phase 2 (automated eval system) implemented but **commented out**, pending
team review before it's wired back in.

## Overview

This script is the first building block for testing Google's Gemini Live
API against Presenter Prep's use case: real-time, multimodal (audio, video,
text) coaching interactions. It exists to answer two questions before any
of this goes into the product:

1. **Does the Live API behave the way we need it to**, across all three
   input types and both output modes (spoken vs. written), with acceptable
   latency and reliability?
2. **(Phase 2)** Can we score Gemini's responses automatically against
   criteria the Presenter Prep team defines, so regressions get caught
   without a human listening to every test run?

Phase 1 is done and is what this README documents for day-to-day use.
Phase 2's design is documented here too, so whoever reviews it has full
context, but the code path is currently disabled.

## Architecture

### Component responsibilities

| Component | Responsibility |
|---|---|
| CLI (`argparse` subcommands: `text`, `audio`, `video`) | Parses input, picks the model + response modality, dispatches to the tester |
| `convert_audio_to_pcm()` / `extract_video_frames()` | Normalize arbitrary audio/video files into the exact formats the Live API requires, via `ffmpeg` |
| `GeminiLiveTester` | Owns a single Live API WebSocket session: builds the connection config, streams input in, reads the streamed response back out |
| `TurnResult` | Unified result object. Exposes one `.response_text` property regardless of whether the session ran in `AUDIO` or `TEXT` modality, so nothing downstream needs to know which mode produced it |
| `Scorer` / `EvalCase` / `EvalRunner` / `LLMJudge` *(commented out — Phase 2)* | Batch evaluation of Gemini's responses against a JSON dataset of Presenter-Prep-defined expected criteria |

### Request flow (Phase 1, active)

```
                    ┌─────────────────────────────────┐
                    │  CLI (argparse subcommands)      │
                    │  text | audio | video            │
                    └────────────────┬──────────────────┘
                                     │
            ┌─────────────────────────┼─────────────────────────┐
            │                        │                          │
       text prompt              audio file                video file
            │                        │                          │
            │              ┌─────────▼─────────┐     ┌──────────▼──────────┐
            │              │ convert_audio_to_  │     │ extract_video_      │
            │              │ pcm()  (ffmpeg)    │     │ frames()  (ffmpeg)  │
            │              │ → 16kHz mono PCM   │     │ → JPEG frames @1fps │
            │              └─────────┬─────────┘     └──────────┬──────────┘
            │                        │                          │
            └─────────────────────────┼─────────────────────────┘
                                     │
                          ┌───────────▼────────────┐
                          │   GeminiLiveTester       │
                          │  (owns one WS session)   │
                          │                          │
                          │ 1. Pick model + config    │
                          │    for response_modality  │
                          │ 2. client.aio.live.connect│
                          │ 3. send_realtime_input    │
                          │    (per chunk/frame)      │
                          │ 4. session.receive()      │
                          │    → collect transcript,  │
                          │      audio, usage, latency│
                          └───────────┬────────────┘
                                     │
                          ┌───────────▼────────────┐
                          │      TurnResult          │
                          │  text / transcript /     │
                          │  audio bytes / latency /  │
                          │  token usage              │
                          └───────────┬────────────┘
                                     │
                          ┌───────────▼────────────┐
                          │    print_report()        │
                          │  console summary +       │
                          │  response_audio.wav       │
                          │  (if AUDIO modality)      │
                          └───────────────────────────┘
```

### Response modality architecture

The Live API allows **one response modality per session**, so the script
resolves model + modality together rather than treating them as
independent choices:

| `--response-modality` | Model family | Default model | Output |
|---|---|---|---|
| `audio` *(default)* | Native audio | `gemini-3.1-flash-live-preview` | Spoken reply, saved as `.wav`; text is still available via automatic transcription |
| `text` | Half-cascade | `gemini-live-2.5-flash-preview` | Written reply directly, no audio |

Both defaults are overridable with `--model`. Model/modality availability
can vary by API key and region, run the `text_ack_text_out_001` style
smoke test below before relying on `--response-modality text` in CI or a
demo.

### Eval system design (Phase 2 — commented out, pending review)

The eval subsystem is implemented but intentionally disabled until the
Presenter Prep team has reviewed the scoring approach. Documenting the
design here so review doesn't start from zero:

```
eval_dataset.json (Presenter-Prep-authored test cases)
        │
        ▼
EvalRunner.run()
        │
        ├── reuses GeminiLiveTester per (model, modality, system_instruction)
        │
        ▼
TurnResult.response_text
        │
        ▼
Scorer  ──────────────────────────────────────────────
        │ required_keywords / forbidden_keywords (word-boundary matched)
        │ min_words / max_words
        │ max_latency_seconds
        │ reference_answer (token-overlap similarity, no embeddings dep)
        │ judge_rubric (optional, via LLMJudge — separate, non-live
        │               generateContent call, LLM-as-judge, 1–5 score)
        ▼
JSON report (pass/fail per case, per-check detail, pass rate, by-tag rollup)
```

**Why it's off:** scoring correctness for `required_keywords` /
`forbidden_keywords` has been unit-tested (word-boundary matching, to
avoid false positives like `"hi"` matching inside `"nothing"`), but the
**rubric definitions and judge thresholds are not yet Presenter-Prep
reviewed**, and `--judge` mode calls Gemini a second time per case to
grade itself, a cost and reliability tradeoff the team should sign off on
before this runs unattended in CI.

**Before re-enabling:** review `eval_dataset.sample.json`'s criteria
against what Presenter Prep actually considers a good coaching response,
decide whether `judge_rubric` scoring is trustworthy enough to gate on
versus advisory-only, and confirm `--judge-model` (`gemini-flash-latest`)
is the right cost/quality tradeoff for that call volume.

## Project structure

```
gemini_live_test.py        # Main script (this document covers Phase 1 usage)
eval_dataset.sample.json   # Example eval dataset — reference only while Phase 2 is disabled
.env                       # Local only, not committed: GEMINI_API_KEY=...
```

## Prerequisites

- Python 3.10+
- [`ffmpeg`](https://ffmpeg.org/) on `PATH` (macOS: `brew install ffmpeg`)
- A Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey))

## Installation

```bash
# Using uv (recommended, matches the project's existing workflow)
uv pip install google-genai python-dotenv

# or with plain pip
pip install google-genai python-dotenv --break-system-packages
```

`python-dotenv` is optional but strongly recommended, it's what lets the
script pick up `GEMINI_API_KEY` from a `.env` file automatically. Without
it, export the key manually every session (see Configuration below).

## Configuration

Create a `.env` file in the directory you'll run the script from:

```
GEMINI_API_KEY=your-key-here
```

The script loads this automatically at startup if `python-dotenv` is
installed. If it isn't, or the `.env` file isn't in the current or a
parent directory, export the key directly instead:

```bash
export GEMINI_API_KEY="your-key-here"
```

## Usage

All commands below assume you're in the directory containing
`gemini_live_test.py` and your `.env` file (or exported key).

### Text input

```bash
# Spoken response (default modality), saved to response_audio.wav
uv run python gemini_live_test.py text -t "Explain what makes a good elevator pitch."

# Written response, no audio
uv run python gemini_live_test.py text --response-modality text -t "Same question, as text."

# Prompt from a file instead of inline
uv run python gemini_live_test.py text -i prompt.txt
```

### Audio input

```bash
uv run python gemini_live_test.py audio --input sample_pitch.mp3 --response-modality text
```
Accepts any audio (or video, audio track only) format `ffmpeg` can read,
mp3, wav, m4a, flac, mp4, mov, etc., automatically converted to the 16kHz
mono PCM the Live API requires.

### Video input

```bash
uv run python gemini_live_test.py video --input clip.mp4 --fps 1 --max-frames 10 \
  -t "Describe the presenter's pacing and body language in this clip."
```
Frames are sampled at 1 fps by default (the Live API's practical ceiling
for video) and capped at `--max-frames` to stay within the API's 2-minute
audio+video session limit.

### Common flags (all three subcommands)

| Flag | Default | Purpose |
|---|---|---|
| `--response-modality {audio,text}` | `audio` | Spoken vs. written reply; selects model family accordingly |
| `--model` | *(auto, per modality)* | Override the Live API model |
| `--output-audio` | `response_audio.wav` | Where spoken replies are saved (ignored in text modality) |
| `--voice` | *(API default)* | Prebuilt voice name (e.g. `Kore`), audio modality only |
| `--system` | *(built-in coaching-analyst persona)* | Override the system instruction |
| `--api-version` | *(SDK default)* | e.g. `v1alpha` for preview-only features |
| `-v` / `--verbose` | off | Debug-level logging (top-level flag, before the subcommand) |

## Output format

Every run prints a summary like:

```
============================================================
LIVE API TEST RESULT
============================================================
Input transcription : ...              (audio/video input only)
Model transcript    : ...              (audio response modality)
Model text          : ...              (text response modality)
Audio response      : saved 4.2s to response_audio.wav
Total tokens        : 187
Latency             : 2.34s
============================================================
```

`Latency` is measured end-to-end: from the first byte of input sent to the
turn completing, the number that matters for a real-time coaching UX, not
just server processing time.

## Known limitations

- **One response modality per session.** You cannot get both audio and
  text back from the same call; the script always requests one or the
  other and relies on automatic transcription to get text out of an audio
  session.
- **Model/modality compatibility is account- and region-dependent.**
  Google's own documentation has been inconsistent on which models accept
  `TEXT` response modality; verify with a quick smoke test before
  depending on it.
- **Session duration caps.** 15 minutes for audio-only sessions, 2 minutes
  for audio+video. This script runs single, short turns, well within
  those limits, but keep them in mind if this logic is extended into
  longer coaching sessions later.
- **Live API is in preview.** Expect occasional instability independent of
  anything in this script.

## Troubleshooting

**`No API key found`** — `.env` isn't being picked up, or `python-dotenv`
isn't installed. Confirm the file is in the working directory and
`pip show python-dotenv` succeeds, or export the key directly.

**`ffmpeg was not found on PATH`** — install it (`brew install ffmpeg` on
macOS) and confirm with `ffmpeg -version`.

**`timed out during opening handshake`** — the WebSocket connection to
Google's API never completed. This is a network-layer issue (DNS,
firewall, or VPN/proxy interference), not an application error from the
script. Confirm basic connectivity first:
```bash
nslookup generativelanguage.googleapis.com
curl -v --max-time 10 https://generativelanguage.googleapis.com/
```
If either of those hangs or fails, the problem is upstream of this script
(local network, corporate VPN, or DNS resolver), not something to debug in
the code.

## Roadmap

- [x] Phase 1: Multimodal (text/audio/video) input, dual output modality
      (audio/text), single-turn test harness
- [ ] Phase 2: Eval system review and re-enable
  - [ ] Presenter Prep team review of `eval_dataset.sample.json` criteria
  - [ ] Decide on `judge_rubric` / LLM-judge as gating vs. advisory signal
  - [ ] Uncomment `EvalCase` / `Scorer` / `LLMJudge` / `EvalRunner` and the
        `eval` CLI subcommand
  - [ ] Wire eval runs into CI once criteria are approved