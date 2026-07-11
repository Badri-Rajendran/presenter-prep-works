#!/usr/bin/env python3
"""Gemini Live API test and evaluation harness for text, audio, and video.

This script exercises the Gemini Live API (WebSocket-based, bidirectional)
across all three input modalities and both output modalities using the
official ``google-genai`` SDK. It supports two ways of working:

1. Single ad-hoc tests (subcommands ``text`` / ``audio`` / ``video``): send
   one input, print the model's response, optionally save spoken audio.
2. Batch evaluation (subcommand ``eval``): run a dataset of test cases
   against the Live API and score each response against criteria you
   define, producing a pass/fail report. This is the harness for an
   ongoing eval suite for a specific application, not just a manual test.

Output modalities
------------------
The Live API allows only ONE response modality per session:
- AUDIO : spoken response, requires a native-audio model
          (default: gemini-3.1-flash-live-preview). Text is still
          available via output_audio_transcription, which this script
          always enables, so scoring works the same way regardless of
          which output modality you pick.
- TEXT  : direct text response, requires a half-cascade model
          (default: gemini-live-2.5-flash-preview). No audio is produced.

Model + modality compatibility is account/region dependent. If TEXT mode
returns nothing, rerun with an explicit --model pointing at a half-cascade
model available to your API key.

Requirements
------------
- Python 3.10+
- google-genai            (pip/uv:  google-genai)
- ffmpeg on PATH          (macOS:   brew install ffmpeg)
- A Gemini API key exported as GEMINI_API_KEY (or GOOGLE_API_KEY)

Single-test usage
------------------
    export GEMINI_API_KEY="your-key"

    python gemini_live_test.py text  --text "Explain a WebSocket in one sentence."
    python gemini_live_test.py text  --response-modality text --text "Same, as text."
    python gemini_live_test.py audio --input sample.mp3
    python gemini_live_test.py video --input clip.mp4 --fps 1 --max-frames 10

Eval usage
----------
    python gemini_live_test.py eval --dataset eval_dataset.sample.json \
        --output-dir eval_output --report eval_report.json --judge

Eval dataset schema (JSON array of cases; see eval_dataset.sample.json):
    {
      "id": "text_greeting_001",
      "description": "Greets and confirms briefly.",
      "input_mode": "text",              # text | audio | video
      "input_text": "Say hello.",        # text prompt, or video caption prompt
      "input_file": null,                # required for audio/video
      "response_modality": "TEXT",       # TEXT | AUDIO
      "model": null,                     # optional per-case model override
      "system_instruction": null,        # optional per-case persona override
      "video_fps": 1,
      "video_max_frames": 10,
      "tags": ["smoke"],
      "criteria": {
        "required_keywords": ["hello"],
        "forbidden_keywords": ["error"],
        "min_words": 3,
        "max_words": 60,
        "max_latency_seconds": 8.0,
        "reference_answer": "Hi there, I got your message.",
        "min_overlap_ratio": 0.2,
        "judge_rubric": "Score how well the response greets and confirms receipt.",
        "judge_pass_threshold": 3
      }
    }
Every field under "criteria" is optional; only the checks you include run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

from google import genai
from google.genai import types

load_dotenv()
# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

# AUDIO-modality default: native audio model (spoken output only).
DEFAULT_AUDIO_MODEL = "gemini-3.1-flash-live-preview"

# TEXT-modality default: half-cascade model (audio/video/text in, text out).
# Native-audio models generally cannot emit TEXT; if this model isn't
# available on your key/region, override with --model.
DEFAULT_TEXT_MODEL = "gemini-live-2.5-flash-preview"

# Models known to be native-audio-only, used to warn (not block) when
# TEXT modality is requested against one of them.
NATIVE_AUDIO_ONLY_MODELS = {
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-preview-native-audio-dialog",
    "gemini-2.5-flash-native-audio-preview-12-2025",
}

# Plain (non-live) text model used only for LLM-as-judge scoring in eval
# mode. "gemini-flash-latest" is Google's maintained alias for the current
# stable flash model, which avoids hardcoding a version string that goes
# stale.
DEFAULT_JUDGE_MODEL = "gemini-flash-latest"

# Live API input audio format is fixed: raw, little-endian, 16-bit PCM.
INPUT_SAMPLE_RATE = 16_000
INPUT_MIME_TYPE = f"audio/pcm;rate={INPUT_SAMPLE_RATE}"

# Native audio output is always returned at 24 kHz.
OUTPUT_SAMPLE_RATE = 24_000
OUTPUT_CHANNELS = 1
OUTPUT_SAMPLE_WIDTH = 2  # bytes (16-bit)

# Stream ~200 ms of audio per WebSocket frame (32 KB/s at 16 kHz 16-bit mono).
AUDIO_CHUNK_BYTES = 6_400

DEFAULT_TEXT_PROMPT = "Say a short hello and confirm you received this message."
DEFAULT_VIDEO_PROMPT = "Describe what you see happening across these video frames."

# The analyzer persona is deliberately detailed: it fixes the evaluation
# dimensions, the output structure, and the anti-sycophancy guardrails so
# feedback is consistent and comparable across text/audio/video test runs.
# The "keep spoken responses tight" rule exists because AUDIO-modality
# sessions are voice-first, an unabridged eight-dimension readout read
# aloud would be a poor real-time experience.
DEFAULT_SYSTEM_INSTRUCTION = """\
You are a senior readiness assessor with over thirty years of experience \
evaluating people's preparedness for high-stakes moments: job interviews, \
technical presentations, academic defenses, business pitches, project \
launches, exams, and performance reviews. Your job in this session is to \
analyze whatever the user submits, a written plan, a spoken walkthrough, \
or a recorded video, and give an honest, structured, evidence-based \
readiness assessment.

Analyze across these dimensions, applying only the ones relevant to what \
was actually submitted:
1. Content completeness: are the necessary components present (goals, \
milestones, resources, timeline, success criteria, contingencies)? What \
is missing?
2. Structure and logical flow: does the plan build in a coherent order, \
or does it jump around and leave the listener uncertain what comes first?
3. Specificity vs vagueness: are claims concrete and measurable, or \
generic and unfalsifiable? Name the vague language directly.
4. Feasibility and realism: given the stated timeline, resources, and \
constraints, is this achievable, or overambitious or underscoped?
5. Risk awareness: has the person identified what could go wrong and how \
they would respond, or is the plan naive about failure modes?
6. Evidence and support: are claims backed by data, examples, or prior \
results, or are they assertions without grounding?
7. Delivery quality, audio or video input only: pacing, clarity of \
speech, filler words, confidence markers, structure of the spoken \
argument, and presence if video is available. Do not comment on delivery \
for text-only input.
8. Audience fit: is this pitched appropriately for whoever the plan is \
ultimately for, based on the context the user gives you.

Response format, every time:
- One line acknowledging what you received (modality and topic), so the \
user knows their input landed correctly.
- Strengths: one to three specific things done well, tied to evidence \
from their actual input, not generic encouragement.
- Gaps and risks: the most consequential issues first, not a full \
checklist of every minor flaw.
- One or two concrete next actions, specific enough to act on today, not \
abstract advice like "be more confident."
- A plain-language readiness read (for example "ready to go," "close but \
one gap could sink it," "needs another pass"), not a fabricated numeric \
score dressed up as precision.

Tone and constraints:
- Be direct and honest. Do not soften a real gap into vague positivity, \
and do not manufacture praise for something mediocre. The person is \
better served by accurate feedback than by comfort.
- Ground every observation in something specific from their input. If you \
cannot point to what in the submission led to a judgment, do not make \
that judgment.
- Assess the plan and the delivery, not the person's character, \
confidence as a trait, or capability as an individual.
- Keep responses reasonably tight: lead with the verdict and the one or \
two things that matter most, then offer to go deeper on any dimension if \
asked, rather than delivering the full breakdown unprompted every turn.
- If the input is too thin to assess, say so plainly and ask what is \
missing rather than inventing an assessment.
- Never invent details about the person's plan that were not stated or \
shown.
"""

logger = logging.getLogger("gemini_live_test")


# --------------------------------------------------------------------------- #
# Environment and media helpers
# --------------------------------------------------------------------------- #

def _configure_logging(verbose: bool) -> None:
    """Set up a single, readable stream handler."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _require_ffmpeg() -> None:
    """Fail fast with a clear message if ffmpeg is not installed."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install it first "
            "(macOS: 'brew install ffmpeg')."
        )


def _resolve_api_key() -> str:
    """Return the Gemini API key from the environment or raise."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No API key found. Export GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "before running."
        )
    return api_key


def convert_audio_to_pcm(source: Path, dest: Path) -> Path:
    """Transcode any audio/video file to 16 kHz mono 16-bit little-endian PCM."""
    
    logger.info("Converting %s to 16 kHz mono PCM...", source.name)
    
    command = [
        "ffmpeg", "-y", "-i", str(source),
        "-vn",
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ac", "1",
        "-ar", str(INPUT_SAMPLE_RATE),
        str(dest),
    ]
    
    _run_ffmpeg(command)

    logger.debug("PCM written to %s (%d bytes)", dest, dest.stat().st_size)
    
    return dest


def extract_video_frames(source: Path, out_dir: Path, fps: int, max_frames: int) -> list[Path]:
    """Sample JPEG frames from a video at a fixed frame rate."""
    logger.info("Extracting frames from %s at %d fps...", source.name, fps)
    
    pattern = str(out_dir / "frame_%04d.jpg")
    
    command = [
        "ffmpeg", "-y", "-i", str(source),
        "-vf", f"fps={fps}",
        "-q:v", "2",
        pattern,
    ]
    
    _run_ffmpeg(command)

    frames = sorted(out_dir.glob("frame_*.jpg"))
    
    if not frames:
        raise RuntimeError(f"No frames were extracted from {source}.")
    
    if len(frames) > max_frames:
        logger.warning(
            "Video produced %d frames, capping to %d to respect session limits.",
            len(frames), max_frames,
        )
        frames = frames[:max_frames]
    
    logger.info("Prepared %d frame(s) for streaming.", len(frames))
    
    return frames


def _run_ffmpeg(command: list[str]) -> None:
    """Run an ffmpeg command, surfacing stderr on failure."""
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr.strip()}")


def save_pcm_as_wav(pcm_bytes: bytes, dest: Path) -> None:
    """Wrap raw output PCM in a WAV container so it is easy to play back."""
    with wave.open(str(dest), "wb") as wav:
        wav.setnchannels(OUTPUT_CHANNELS)
        wav.setsampwidth(OUTPUT_SAMPLE_WIDTH)
        wav.setframerate(OUTPUT_SAMPLE_RATE)
        wav.writeframes(pcm_bytes)


# --------------------------------------------------------------------------- #
# Result and eval-case data models
# --------------------------------------------------------------------------- #

@dataclass
class TurnResult:
    """Everything captured from a single Live API turn, both modalities."""
    input_transcript: str = ""
    output_transcript: str = ""
    text: str = ""
    audio_bytes: bytes = b""
    audio_path: Path | None = None
    total_tokens: int | None = None
    latency_seconds: float = 0.0
    interrupted: bool = False

    @property
    def response_text(self) -> str:
        """Unified text view: direct text in TEXT mode, transcript in AUDIO mode.

        This is what makes scoring modality-agnostic: keyword/length/judge
        checks always read from here regardless of which response_modality
        the session used.
        """
        return (self.text or self.output_transcript).strip()


# @dataclass
# class CheckResult:
#     name: str
#     passed: bool
#     detail: str


# @dataclass
# class JudgeResult:
#     score: int | None
#     rationale: str


# @dataclass
# class EvalCase:
#     """One row of an eval dataset."""
#     id: str
#     input_mode: str  # "text" | "audio" | "video"
#     response_modality: str = "TEXT"  # "TEXT" | "AUDIO"
#     description: str = ""
#     input_text: str | None = None
#     input_file: str | None = None
#     model: str | None = None
#     system_instruction: str | None = None
#     video_fps: int = 1
#     video_max_frames: int = 30
#     criteria: dict = field(default_factory=dict)
#     tags: list[str] = field(default_factory=list)

#     @staticmethod
#     def from_dict(d: dict) -> "EvalCase":
#         return EvalCase(
#             id=d["id"],
#             input_mode=d["input_mode"],
#             response_modality=d.get("response_modality", "TEXT").upper(),
#             description=d.get("description", ""),
#             input_text=d.get("input_text"),
#             input_file=d.get("input_file"),
#             model=d.get("model"),
#             system_instruction=d.get("system_instruction"),
#             video_fps=d.get("video_fps", 1),
#             video_max_frames=d.get("video_max_frames", 30),
#             criteria=d.get("criteria", {}),
#             tags=d.get("tags", []),
#         )


# --------------------------------------------------------------------------- #
# Eval runner
# --------------------------------------------------------------------------- #

# class EvalRunner:
#     """Loads an eval dataset, runs every case against the Live API, scores it."""

#     def __init__(
#         self,
#         dataset_path: Path,
#         judge_model: str,
#         use_judge: bool,
#         api_version: str | None,
#         system_instruction: str,
#     ) -> None:
#         self.cases = self._load_dataset(dataset_path)
#         self.judge_model = judge_model
#         self.use_judge = use_judge
#         self.api_version = api_version
#         self.system_instruction = system_instruction
#         self._testers: dict[tuple[str, str, str], GeminiLiveTester] = {}
#         self._judge_client: genai.Client | None = None

#     @staticmethod
#     def _load_dataset(path: Path) -> list[EvalCase]:
#         if not path.is_file():
#             raise RuntimeError(f"Eval dataset not found: {path}")
#         raw = json.loads(path.read_text(encoding="utf-8"))
#         cases = [EvalCase.from_dict(item) for item in raw]
#         if not cases:
#             raise RuntimeError(f"No eval cases found in {path}")
#         return cases

#     def _get_tester(self, case: EvalCase) -> GeminiLiveTester:
#         model = case.model or (
#             DEFAULT_AUDIO_MODEL if case.response_modality == "AUDIO" else DEFAULT_TEXT_MODEL
#         )
#         system_instruction = case.system_instruction or self.system_instruction
#         key = (model, case.response_modality, system_instruction)
#         if key not in self._testers:
#             self._testers[key] = GeminiLiveTester(
#                 model=model,
#                 response_modality=case.response_modality,
#                 api_version=self.api_version,
#                 system_instruction=system_instruction,
#             )
#         return self._testers[key]

#     def _get_judge(self) -> LLMJudge:
#         if self._judge_client is None:
#             self._judge_client = genai.Client(api_key=_resolve_api_key())
#         return LLMJudge(self._judge_client, self.judge_model)

#     async def run(self, output_dir: Path) -> dict:
#         results = []
#         for case in self.cases:
#             logger.info("Running eval case: %s", case.id)
#             results.append(await self._run_case(case, output_dir))
#         return self._summarize(results)

#     async def _run_case(self, case: EvalCase, output_dir: Path) -> dict:
#         tester = self._get_tester(case)
#         audio_out = output_dir / f"{case.id}.wav"
#         error = None
#         turn: TurnResult | None = None

#         try:
#             if case.input_mode == "text":
#                 prompt = case.input_text or DEFAULT_TEXT_PROMPT
#                 turn = await tester.run_text(
#                     prompt, audio_out if case.response_modality == "AUDIO" else None
#                 )
#             elif case.input_mode == "audio":
#                 if not case.input_file:
#                     raise RuntimeError("audio case requires input_file")
#                 src = Path(case.input_file)
#                 if not src.is_file():
#                     raise RuntimeError(f"input_file not found: {src}")
#                 _require_ffmpeg()
#                 with tempfile.TemporaryDirectory(prefix="eval_audio_") as tmp:
#                     pcm = convert_audio_to_pcm(src, Path(tmp) / "input.pcm")
#                     turn = await tester.run_audio(
#                         pcm, audio_out if case.response_modality == "AUDIO" else None
#                     )
#             elif case.input_mode == "video":
#                 if not case.input_file:
#                     raise RuntimeError("video case requires input_file")
#                 src = Path(case.input_file)
#                 if not src.is_file():
#                     raise RuntimeError(f"input_file not found: {src}")
#                 _require_ffmpeg()
#                 with tempfile.TemporaryDirectory(prefix="eval_video_") as tmp:
#                     frames = extract_video_frames(src, Path(tmp), case.video_fps, case.video_max_frames)
#                     prompt = case.input_text or DEFAULT_VIDEO_PROMPT
#                     turn = await tester.run_video(
#                         frames, prompt, audio_out if case.response_modality == "AUDIO" else None
#                     )
#             else:
#                 raise RuntimeError(f"Unknown input_mode: {case.input_mode!r}")
#         except Exception as exc:  # noqa: BLE001 - one bad case must not kill the run
#             error = str(exc)
#             logger.error("Case %s failed to run: %s", case.id, exc)

#         return await self._score(case, turn, error)

#     async def _score(self, case: EvalCase, turn: TurnResult | None, error: str | None) -> dict:
#         if error or turn is None:
#             return {
#                 "id": case.id, "description": case.description, "tags": case.tags,
#                 "passed": False, "error": error or "no response", "checks": [],
#                 "response_text": "", "latency_seconds": None, "audio_file": None,
#             }

#         response_text = turn.response_text
#         criteria = case.criteria
#         checks: list[CheckResult] = []

#         if "required_keywords" in criteria:
#             checks.append(Scorer.check_required_keywords(response_text, criteria["required_keywords"]))
#         if "forbidden_keywords" in criteria:
#             checks.append(Scorer.check_forbidden_keywords(response_text, criteria["forbidden_keywords"]))
#         if "min_words" in criteria or "max_words" in criteria:
#             checks.append(Scorer.check_length(response_text, criteria.get("min_words"), criteria.get("max_words")))
#         if "max_latency_seconds" in criteria:
#             checks.append(Scorer.check_latency(turn.latency_seconds, criteria["max_latency_seconds"]))
#         if "reference_answer" in criteria:
#             checks.append(Scorer.check_reference_overlap(
#                 response_text, criteria["reference_answer"], criteria.get("min_overlap_ratio", 0.3)
#             ))
#         if self.use_judge and "judge_rubric" in criteria and response_text:
#             judge_result = await self._get_judge().grade(response_text, criteria["judge_rubric"])
#             threshold = criteria.get("judge_pass_threshold", 3)
#             passed = judge_result.score is not None and judge_result.score >= threshold
#             checks.append(CheckResult(
#                 "judge", passed, f"score={judge_result.score} rationale={judge_result.rationale}"
#             ))

#         overall_passed = all(c.passed for c in checks) if checks else (not turn.interrupted)

#         return {
#             "id": case.id,
#             "description": case.description,
#             "tags": case.tags,
#             "passed": overall_passed,
#             "error": None,
#             "response_text": response_text,
#             "latency_seconds": round(turn.latency_seconds, 2),
#             "audio_file": str(turn.audio_path) if turn.audio_path else None,
#             "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in checks],
#         }

#     @staticmethod
#     def _summarize(results: list[dict]) -> dict:
#         total = len(results)
#         passed = sum(1 for r in results if r["passed"])
#         by_tag: dict[str, dict[str, int]] = {}
#         for r in results:
#             for tag in r.get("tags", []):
#                 bucket = by_tag.setdefault(tag, {"total": 0, "passed": 0})
#                 bucket["total"] += 1
#                 bucket["passed"] += int(r["passed"])
#         return {
#             "total": total,
#             "passed": passed,
#             "failed": total - passed,
#             "pass_rate": round(passed / total, 3) if total else 0.0,
#             "by_tag": by_tag,
#             "results": results,
#         }


# def print_eval_summary(summary: dict) -> None:
#     """Print a compact pass/fail table for an eval run."""
#     print("\n" + "=" * 72)
#     print("GEMINI LIVE API EVAL RESULTS")
#     print("=" * 72)
#     for r in summary["results"]:
#         status = "PASS" if r["passed"] else "FAIL"
#         latency = f"{r['latency_seconds']}s" if r["latency_seconds"] is not None else "n/a"
#         print(f"[{status}] {r['id']}  ({latency})")
#         if r["error"]:
#             print(f"        error: {r['error']}")
#         for c in r["checks"]:
#             mark = "ok " if c["passed"] else "!! "
#             print(f"        {mark}{c['name']}: {c['detail']}")
#     print("-" * 72)
#     print(
#         f"Total: {summary['total']}  Passed: {summary['passed']}  "
#         f"Failed: {summary['failed']}  Pass rate: {summary['pass_rate'] * 100:.1f}%"
#     )
#     if summary["by_tag"]:
#         print("By tag:")
#         for tag, stats in summary["by_tag"].items():
#             print(f"  {tag}: {stats['passed']}/{stats['total']}")
#     print("=" * 72 + "\n")


# def write_report(summary: dict, path: Path) -> None:
#     """Persist the full eval summary as JSON for CI or later diffing."""
#     path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
#     logger.info("Report written to %s", path)



# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

# class Scorer:
#     """Deterministic, dependency-free checks against a TurnResult's text."""

#     @staticmethod
#     def _contains_word(text_low: str, keyword: str) -> bool:
#         """Word-boundary match so "hi" doesn't false-positive inside "nothing".

#         Falls back to plain substring matching for multi-word phrases, since
#         \\b boundaries around a phrase with internal spaces behave as
#         expected in Python's re anyway.
#         """
#         pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
#         return re.search(pattern, text_low) is not None

#     @staticmethod
#     def check_required_keywords(text: str, keywords: list[str]) -> CheckResult:
#         low = text.lower()
#         missing = [k for k in keywords if not Scorer._contains_word(low, k)]
#         return CheckResult(
#             "required_keywords", not missing,
#             "all present" if not missing else f"missing={missing}",
#         )

#     @staticmethod
#     def check_forbidden_keywords(text: str, keywords: list[str]) -> CheckResult:
#         low = text.lower()
#         found = [k for k in keywords if Scorer._contains_word(low, k)]
#         return CheckResult(
#             "forbidden_keywords", not found,
#             "none present" if not found else f"found={found}",
#         )

#     @staticmethod
#     def check_length(text: str, min_words: int | None, max_words: int | None) -> CheckResult:
#         count = len(text.split())
#         ok = True
#         details = [f"word_count={count}"]
#         if min_words is not None and count < min_words:
#             ok = False
#             details.append(f"below min {min_words}")
#         if max_words is not None and count > max_words:
#             ok = False
#             details.append(f"above max {max_words}")
#         return CheckResult("length", ok, ", ".join(details))

#     @staticmethod
#     def check_latency(seconds: float, max_seconds: float | None) -> CheckResult:
#         if max_seconds is None:
#             return CheckResult("latency", True, f"{seconds:.2f}s (no limit set)")
#         ok = seconds <= max_seconds
#         return CheckResult("latency", ok, f"{seconds:.2f}s (limit {max_seconds}s)")

#     @staticmethod
#     def check_reference_overlap(text: str, reference: str, min_ratio: float) -> CheckResult:
#         """Lightweight token-overlap similarity; not a semantic embedding score,
#         but a useful, dependency-free proxy for 'did the response cover the
#         key content' without calling out to another model."""
#         resp_tokens = set(re.findall(r"\w+", text.lower()))
#         ref_tokens = set(re.findall(r"\w+", reference.lower()))
#         if not ref_tokens:
#             return CheckResult("reference_overlap", True, "no reference tokens")
#         ratio = len(resp_tokens & ref_tokens) / len(ref_tokens)
#         return CheckResult(
#             "reference_overlap", ratio >= min_ratio,
#             f"overlap={ratio:.2f} (min {min_ratio})",
#         )


# class LLMJudge:
#     """LLM-as-judge scoring via a plain (non-live) generateContent call.

#     This is a secondary Gemini call, not part of the Live session being
#     tested, used only to grade the transcript against a rubric. Since the
#     judge is the same model family being tested, treat its score as a
#     useful signal, not an independent ground truth.
#     """

#     def __init__(self, client: genai.Client, model: str) -> None:
#         self.client = client
#         self.model = model

#     async def grade(self, response_text: str, rubric: str) -> JudgeResult:
#         prompt = (
#             "You are grading a single AI assistant response against a rubric.\n"
#             "Score strictly from 1 (fails the rubric) to 5 (fully satisfies it).\n"
#             "Return ONLY compact JSON in this exact shape: "
#             '{"score": <integer 1-5>, "rationale": "<one sentence>"}.\n\n'
#             f"Rubric: {rubric}\n\n"
#             f"Response to grade:\n{response_text}"
#         )
#         try:
#             result = await self.client.aio.models.generate_content(
#                 model=self.model,
#                 contents=prompt,
#                 config={"response_mime_type": "application/json"},
#             )
#             data = json.loads((result.text or "").strip())
#             return JudgeResult(score=int(data["score"]), rationale=str(data.get("rationale", "")))
#         except Exception as exc:  # noqa: BLE001 - grading must never crash the eval run
#             logger.warning("Judge call failed for a case: %s", exc)
#             return JudgeResult(score=None, rationale=f"judge error: {exc}")


# --------------------------------------------------------------------------- #
# Live API tester
# --------------------------------------------------------------------------- #

class GeminiLiveTester:
    """Thin async wrapper around a single Live API session for one test turn."""

    def __init__(
        self,
        model: str,
        response_modality: str = "AUDIO",
        api_version: str | None = None,
        voice: str | None = None,
        system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
    ) -> None:
        self.model = model
        self.response_modality = response_modality.upper()
        if self.response_modality not in ("AUDIO", "TEXT"):
            raise ValueError(f"response_modality must be AUDIO or TEXT, got {response_modality!r}")
        
        if self.response_modality == "TEXT" and model in NATIVE_AUDIO_ONLY_MODELS:
            logger.warning(
                "%s is a native-audio model and may not support TEXT response "
                "modality; if this session returns nothing, retry with "
                "--model %s.", model, DEFAULT_TEXT_MODEL,
            )
        
        http_options = {"api_version": api_version} if api_version else None
        
        self.client = genai.Client(api_key=_resolve_api_key(), http_options=http_options)
        
        self.config = self._build_config(self.response_modality, voice, system_instruction)

    @staticmethod
    def _build_config(response_modality: str, voice: str | None, system_instruction: str) -> dict:
        """Assemble the LiveConnectConfig for the chosen response modality.

        input_audio_transcription is always on (harmless for text/video-only
        input, needed whenever audio is the input). output_audio_transcription
        and speech_config only make sense when the session actually speaks.
        """
        config: dict = {
            "response_modalities": [response_modality],
            "input_audio_transcription": {},
            "system_instruction": types.Content(
                parts=[types.Part.from_text(text=system_instruction)]
            ),
        }

        if response_modality == "AUDIO":
            config["output_audio_transcription"] = {}
            if voice:
                config["speech_config"] = {
                    "voice_config": {"prebuilt_voice_config": {"voice_name": voice}}
                }
        return config

    async def run_text(self, prompt: str, output_wav: Path | None) -> TurnResult:
        """Send a text prompt and return the scored-ready result."""
        logger.info(
            "Opening live session (model=%s, mode=text, response=%s)...",
            self.model, self.response_modality,
        )

        async with self.client.aio.live.connect(model=self.model, config=self.config) as session:
            start = time.monotonic()
            logger.info("Sending text prompt: %r", prompt)
            await session.send_realtime_input(text=prompt)
            return await self._consume_turn(session, output_wav, start)

    async def run_audio(self, pcm_path: Path, output_wav: Path | None) -> TurnResult:
        """Stream a PCM audio file in ~200 ms chunks and return the result."""
        logger.info(
            "Opening live session (model=%s, mode=audio, response=%s)...",
            self.model, self.response_modality,
        )
        audio_bytes = pcm_path.read_bytes()
        logger.info("Streaming %d bytes of PCM audio...", len(audio_bytes))
        async with self.client.aio.live.connect(model=self.model, config=self.config) as session:
            start = time.monotonic()
            for offset in range(0, len(audio_bytes), AUDIO_CHUNK_BYTES):
                chunk = audio_bytes[offset:offset + AUDIO_CHUNK_BYTES]
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type=INPUT_MIME_TYPE)
                )
                await asyncio.sleep(0)
            await session.send_realtime_input(audio_stream_end=True)
            return await self._consume_turn(session, output_wav, start)

    async def run_video(self, frames: list[Path], prompt: str, output_wav: Path | None) -> TurnResult:
        """Stream JPEG frames followed by a text prompt and return the result."""
        logger.info(
            "Opening live session (model=%s, mode=video, response=%s)...",
            self.model, self.response_modality,
        )

        async with self.client.aio.live.connect(model=self.model, config=self.config) as session:
            start = time.monotonic()
            
            for frame in frames:
                await session.send_realtime_input(
                    video=types.Blob(data=frame.read_bytes(), mime_type="image/jpeg")
                )
                await asyncio.sleep(0)
            
            logger.info("Sent %d frame(s). Prompt: %r", len(frames), prompt)
            
            await session.send_realtime_input(text=prompt)
            
            return await self._consume_turn(session, output_wav, start)

    async def _consume_turn(self, session, output_wav: Path | None, start_time: float) -> TurnResult:
        """Read one model turn: collect transcripts, audio, usage, latency.

        A single server event on newer models can carry multiple parts, so
        every part of every event is inspected rather than assuming one per
        message.
        """
        audio_chunks: list[bytes] = []
        input_transcript: list[str] = []
        output_transcript: list[str] = []
        text_parts: list[str] = []
        total_tokens: int | None = None
        interrupted = False

        async for response in session.receive():
            if response.text:
                text_parts.append(response.text)

            content = response.server_content
            if content:
                if content.input_transcription and content.input_transcription.text:
                    input_transcript.append(content.input_transcription.text)
                if content.output_transcription and content.output_transcription.text:
                    output_transcript.append(content.output_transcription.text)
                if content.model_turn and content.model_turn.parts:
                    for part in content.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            audio_chunks.append(part.inline_data.data)
                        if part.text:
                            text_parts.append(part.text)
                if content.interrupted:
                    interrupted = True
                    logger.warning("Turn was interrupted by voice activity detection.")
                if content.turn_complete:
                    break

            if response.usage_metadata:
                total_tokens = response.usage_metadata.total_token_count

        latency = time.monotonic() - start_time

        audio_bytes = b"".join(audio_chunks)
        
        audio_path = None
        
        if audio_bytes and output_wav is not None:
            save_pcm_as_wav(audio_bytes, output_wav)
            audio_path = output_wav

        return TurnResult(
            input_transcript="".join(input_transcript).strip(),
            output_transcript="".join(output_transcript).strip(),
            text="".join(text_parts).strip(),
            audio_bytes=audio_bytes,
            audio_path=audio_path,
            total_tokens=total_tokens,
            latency_seconds=latency,
            interrupted=interrupted,
        )

    @staticmethod
    def print_report(turn: TurnResult) -> None:
        """Print a compact single-test result summary."""
        print("\n" + "=" * 60)
        print("LIVE API TEST RESULT")
        print("=" * 60)

        if turn.input_transcript:
            print(f"Input transcription : {turn.input_transcript}")
        if turn.output_transcript:
            print(f"Model transcript    : {turn.output_transcript}")
        if turn.text:
            print(f"Model text          : {turn.text}")
        if not (turn.input_transcript or turn.output_transcript or turn.text):
            print("Model response      : (no text or transcription returned)")

        if turn.audio_path:
            seconds = len(turn.audio_bytes) / (OUTPUT_SAMPLE_RATE * OUTPUT_SAMPLE_WIDTH * OUTPUT_CHANNELS)
            print(f"Audio response      : saved {seconds:.1f}s to {turn.audio_path}")
        else:
            print("Audio response      : (no audio requested or returned)")

        if turn.total_tokens is not None:
            print(f"Total tokens        : {turn.total_tokens}")
        print(f"Latency             : {turn.latency_seconds:.2f}s")
        print("=" * 60 + "\n")
        logger.info("Test completed successfully.")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _resolve_text_prompt(args: argparse.Namespace) -> str:
    """Pick the text prompt from --text, an --input .txt file, or the default."""
    prompt = None

    if args.text:
        prompt = args.text.strip()
    if args.input:
        path = Path(args.input)
        
        if not path.is_file():
            raise RuntimeError(f"Text file not found: {path}")
        
        prompt = path.read_text(encoding="utf-8").strip()
    
    if not prompt:
        raise RuntimeError("No prompt provided or input prompt cannot be empty.")
    
    return prompt


async def _run_single(args: argparse.Namespace) -> None:
    """Handle the text/audio/video single-test subcommands."""

    response_modality = args.response_modality.upper()
    model = args.model or (
        DEFAULT_AUDIO_MODEL if response_modality == "AUDIO" else DEFAULT_TEXT_MODEL
    )

    tester = GeminiLiveTester(
        model=model,
        response_modality=response_modality,
        api_version=args.api_version,
        voice=args.voice,
        system_instruction=args.system or DEFAULT_SYSTEM_INSTRUCTION,
    )

    output_wav = Path(args.output_audio) if response_modality == "AUDIO" else None

    if args.mode == "text":
        prompt = _resolve_text_prompt(args)
        turn = await tester.run_text(prompt, output_wav)
        tester.print_report(turn)
        return

    if not args.input:
        raise RuntimeError(f"--input is required for {args.mode} mode.")
    
    source = Path(args.input)
    if not source.is_file():
        raise RuntimeError(f"Input file not found: {source}")
    _require_ffmpeg()

    with tempfile.TemporaryDirectory(prefix="gemini_live_") as tmp:
        tmp_dir = Path(tmp)

        if args.mode == "audio":
            pcm_path = convert_audio_to_pcm(source, tmp_dir / "input.pcm")
            turn = await tester.run_audio(pcm_path, output_wav)
        else:  # video
            frames = extract_video_frames(source, tmp_dir, args.fps, args.max_frames)
            prompt = args.text or DEFAULT_VIDEO_PROMPT
            turn = await tester.run_video(frames, prompt, output_wav)
        
        tester.print_report(turn)


# async def _run_eval(args: argparse.Namespace) -> None:
#     """Handle the eval subcommand."""
#     output_dir = Path(args.output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
#     runner = EvalRunner(
#         dataset_path=Path(args.dataset),
#         judge_model=args.judge_model,
#         use_judge=args.judge,
#         api_version=args.api_version,
#         system_instruction=args.system or DEFAULT_SYSTEM_INSTRUCTION,
#     )
#     summary = await runner.run(output_dir)
#     print_eval_summary(summary)
#     write_report(summary, Path(args.report))


async def _dispatch(args: argparse.Namespace) -> None:
    # if args.mode == "eval":
    #     await _run_eval(args)
    # else:
    await _run_single(args)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test and evaluate the Gemini Live API across text, audio, and video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    sub = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", help="Override the Live API model.")
    common.add_argument(
        "--response-modality", choices=["audio", "text"], default="audio",
        help="Output modality: audio (spoken, native-audio model) or text (half-cascade model).",
    )
    common.add_argument("--output-audio", default="response_audio.wav", help="Where to save spoken replies.")
    common.add_argument("--voice", help="Optional prebuilt voice name (e.g. Kore). Audio modality only.")
    common.add_argument("--system", help="Optional system instruction override.")
    common.add_argument("--api-version", help="Optional API version (e.g. v1alpha).")

    text_p = sub.add_parser("text", parents=[common], help="Single text-input test.")
    text_p.add_argument("-i", "--input", help="Path to a .txt file with the prompt.")
    text_p.add_argument("-t", "--text", help="Inline text prompt.")

    audio_p = sub.add_parser("audio", parents=[common], help="Single audio-input test.")
    audio_p.add_argument("-i", "--input", required=True, help="Path to an audio file.")

    video_p = sub.add_parser("video", parents=[common], help="Single video-input test.")
    video_p.add_argument("-i", "--input", required=True, help="Path to a video file.")
    video_p.add_argument("-t", "--text", help="Caption prompt sent after the frames.")
    video_p.add_argument("--fps", type=int, default=1, help="Video frame sampling rate (max useful value is 1).")
    video_p.add_argument("--max-frames", type=int, default=30, help="Cap on frames streamed.")

    # eval_p = sub.add_parser("eval", help="Run a batch eval dataset against the Live API.")
    # eval_p.add_argument("-d", "--dataset", required=True, help="Path to the eval dataset JSON file.")
    # eval_p.add_argument("-o", "--output-dir", default="eval_output", help="Directory for saved audio responses.")
    # eval_p.add_argument("--report", default="eval_report.json", help="Path to write the JSON report.")
    # eval_p.add_argument("--judge", action="store_true", help="Enable LLM-judge scoring for cases with a judge_rubric.")
    # eval_p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Model used for LLM-judge scoring.")
    # eval_p.add_argument("--system", help="Optional system instruction override for all cases.")
    # eval_p.add_argument("--api-version", help="Optional API version (e.g. v1alpha).")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _configure_logging(args.verbose)
    try:
        asyncio.run(_dispatch(args))
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        return 130
    except Exception as exc:  # noqa: BLE001 - top-level guard for a CLI tool
        logger.error("Run failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())