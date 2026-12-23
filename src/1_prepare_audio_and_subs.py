#!/usr/bin/env python3
"""
Step 1: Parse DOCX files, transliterate Hinglish -> Devanagari for TTS,
generate dual-voice Edge TTS audio, measure exact durations with ffprobe,
and build a dynamic Hinglish .ass subtitle file.

No paid APIs and no API keys are used.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import edge_tts
from docx import Document
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
TEMP_DIR = ROOT / "temp"
AUDIO_DIR = TEMP_DIR / "audio"
TIMELINE_PATH = TEMP_DIR / "timeline.json"
CAPTIONS_PATH = TEMP_DIR / "captions.ass"

ROHAN_DOCX = INPUT_DIR / "Rohan_Full_Speech.docx"
TARUN_DOCX = INPUT_DIR / "Tarun_Full_Speech.docx"

ROHAN_AVATAR = "input/rohan_avatar.png"
TARUN_AVATAR = "input/tarun_avatar.png"

# Both speakers use the same free Hindi male neural voice, but with
# different persona tuning.
VOICE = "hi-IN-MadhurNeural"
VOICES = {
    "Rohan": {
        "voice": VOICE,
        "rate": "+8%",
        "pitch": "+7Hz",
    },
    "Tarun": {
        "voice": VOICE,
        "rate": "-7%",
        "pitch": "-9Hz",
    },
}

PAUSE_SECONDS = 0.5
FPS = 25
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080


# ---------------------------------------------------------------------------
# DOCX parsing
# ---------------------------------------------------------------------------

def read_non_empty_paragraphs(docx_path: Path) -> list[str]:
    if not docx_path.exists():
        raise FileNotFoundError(f"Input file not found: {docx_path}")

    document = Document(str(docx_path))
    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text and paragraph.text.strip()
    ]

    if not paragraphs:
        raise ValueError(f"No text found in {docx_path}")

    return paragraphs


def parse_rohan_questions() -> list[str]:
    """
    Join all Rohan paragraphs and split strictly at '?'.
    The '?' is re-attached to each question.
    """
    paragraphs = read_non_empty_paragraphs(ROHAN_DOCX)
    text = re.sub(r"\s+", " ", " ".join(paragraphs)).strip()

    if not text:
        raise ValueError("Rohan speech document is empty.")

    raw_questions = re.split(r"(?<=\?)", text)
    questions = [part.strip() for part in raw_questions if part.strip()]

    if not questions:
        raise ValueError("No questions found in Rohan speech document.")

    for question in questions:
        if not question.endswith("?"):
            raise ValueError(
                "Rohan's speech must be split strictly by '?'. "
                f"Found a segment without a trailing '?': {question!r}"
            )

    return questions


def parse_tarun_answers() -> list[str]:
    """
    Each non-empty paragraph is one complete Tarun answer.
    Multi-sentence paragraphs are intentionally kept as one answer block.
    """
    return read_non_empty_paragraphs(TARUN_DOCX)


# ---------------------------------------------------------------------------
# Phonetic transliteration
# ---------------------------------------------------------------------------

def to_devanagari(text: str) -> str:
    """
    Transliterate Latin/Hinglish to Devanagari only for TTS pronunciation.
    The original Hinglish text is preserved for captions and metadata.
    """
    try:
        return transliterate(text, sanscript.ITRANS, sanscript.DEVANAGARI)
    except Exception as exc:
        print(f"[warn] Devanagari transliteration failed; using original text. {exc}")
        return text


# ---------------------------------------------------------------------------
# TTS + ffprobe + WAV conversion
# ---------------------------------------------------------------------------

async def _edge_tts_save(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    output_path: Path,
) -> None:
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch,
    )
    await communicate.save(str(output_path))


def synthesize_tts(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            if output_path.exists():
                output_path.unlink()

            asyncio.run(_edge_tts_save(text, voice, rate, pitch, output_path))

            if output_path.exists() and output_path.stat().st_size > 100:
                return

            raise RuntimeError("Edge TTS produced no usable audio file.")

        except Exception as exc:
            last_error = exc
            print(f"[warn] TTS attempt {attempt} failed: {exc}")
            if attempt < 3:
                time.sleep(2 * attempt)

    raise RuntimeError(f"TTS failed after 3 attempts: {last_error}")


def probe_duration(media_path: Path) -> float:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {media_path}\n"
            f"STDOUT: {result.stdout}\n"
            f"STDERR: {result.stderr}"
        )

    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"Could not parse ffprobe duration for {media_path}: "
            f"{result.stdout!r}"
        ) from exc

    if duration <= 0:
        raise RuntimeError(f"Invalid duration for {media_path}: {duration}")

    return duration


def convert_to_wav(mp3_path: Path, wav_path: Path) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(mp3_path),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"WAV conversion failed for {mp3_path}\n"
            f"STDOUT: {result.stdout}\n"
            f"STDERR: {result.stderr}"
        )


# ---------------------------------------------------------------------------
# Timeline construction
# ---------------------------------------------------------------------------

def make_speech_segment(
    index: int,
    turn_id: int,
    speaker: str,
    role: str,
    text: str,
    start: float,
) -> dict[str, Any]:
    voice_config = VOICES[speaker]

    prefix = "q" if role == "question" else "a"
    base_name = f"{prefix}_{turn_id:03d}_{speaker.lower()}"

    mp3_path = AUDIO_DIR / f"{base_name}.mp3"
    wav_path = AUDIO_DIR / f"{base_name}.wav"

    tts_text = to_devanagari(text)

    print(
        f"[tts] {speaker} {role} turn {turn_id} "
        f"({voice_config['rate']}, {voice_config['pitch']})"
    )
    print(f"      text: {text[:100]}{'...' if len(text) > 100 else ''}")

    synthesize_tts(
        text=tts_text,
        voice=voice_config["voice"],
        rate=voice_config["rate"],
        pitch=voice_config["pitch"],
        output_path=mp3_path,
    )

    duration = probe_duration(mp3_path)
    convert_to_wav(mp3_path, wav_path)

    end = start + duration

    return {
        "index": index,
        "type": "speech",
        "turn_id": turn_id,
        "speaker": speaker,
        "role": role,
        "text": text,
        "tts_text": tts_text,
        "audio_mp3": str(mp3_path.relative_to(ROOT)).replace("\\", "/"),
        "audio_wav": str(wav_path.relative_to(ROOT)).replace("\\", "/"),
        "avatar": ROHAN_AVATAR if speaker == "Rohan" else TARUN_AVATAR,
        "duration": round(duration, 6),
        "start": round(start, 6),
        "end": round(end, 6),
    }


def make_pause_segment(
    index: int,
    turn_id: int,
    start: float,
    duration: float,
) -> dict[str, Any]:
    return {
        "index": index,
        "type": "pause",
        "turn_id": turn_id,
        "speaker": "PAUSE",
        "role": "pause",
        "text": "",
        "tts_text": "",
        "audio_mp3": "",
        "audio_wav": "",
        "avatar": "",
        "duration": round(duration, 6),
        "start": round(start, 6),
        "end": round(start + duration, 6),
    }


def build_timeline(
    questions: list[str],
    answers: list[str],
) -> tuple[list[dict[str, Any]], float]:
    if len(questions) != len(answers):
        raise ValueError(
            "Rohan question count and Tarun answer count must match. "
            f"Found {len(questions)} questions and {len(answers)} answers."
        )

    segments: list[dict[str, Any]] = []
    cursor = 0.0

    for turn_id, (question, answer) in enumerate(
        zip(questions, answers),
        start=1,
    ):
        question_segment = make_speech_segment(
            index=len(segments),
            turn_id=turn_id,
            speaker="Rohan",
            role="question",
            text=question,
            start=cursor,
        )
        segments.append(question_segment)
        cursor = question_segment["end"]

        # Mandatory 0.5-second pause after Rohan's question.
        pause_segment = make_pause_segment(
            index=len(segments),
            turn_id=turn_id,
            start=cursor,
            duration=PAUSE_SECONDS,
        )
        segments.append(pause_segment)
        cursor = pause_segment["end"]

        answer_segment = make_speech_segment(
            index=len(segments),
            turn_id=turn_id,
            speaker="Tarun",
            role="answer",
            text=answer,
            start=cursor,
        )
        segments.append(answer_segment)
        cursor = answer_segment["end"]

        # Pause between Tarun's answer and the next Rohan question.
        if turn_id < len(questions):
            pause_segment = make_pause_segment(
                index=len(segments),
                turn_id=turn_id,
                start=cursor,
                duration=PAUSE_SECONDS,
            )
            segments.append(pause_segment)
            cursor = pause_segment["end"]

    return segments, cursor


# ---------------------------------------------------------------------------
# ASS captions
# ---------------------------------------------------------------------------

def chunk_words(text: str, max_words: int = 5) -> list[str]:
    """
    Create short caption chunks. Prefer 5 words; if the final chunk is
    smaller than 4 words, merge it into the previous chunk.
    """
    words = re.findall(r"\S+", " ".join(text.split()))
    if not words:
        return []

    chunks: list[str] = []
    for start in range(0, len(words), max_words):
        chunks.append(" ".join(words[start : start + max_words]))

    if len(chunks) > 1 and len(chunks[-1].split()) < 4:
        chunks[-2] = f"{chunks[-2]} {chunks.pop()}"

    return chunks


def ass_escape(text: str) -> str:
    # Keep words intact; only escape ASS control characters.
    text = text.replace("\\", "\\\\")
    text = text.replace("{", "\\{")
    text = text.replace("}", "\\}")
    text = text.replace("\n", " ")
    return text


def ass_time_from_centiseconds(total_cs: int) -> str:
    total_cs = max(0, total_cs)
    hours = total_cs // 360000
    total_cs %= 360000
    minutes = total_cs // 6000
    total_cs %= 6000
    seconds = total_cs // 100
    centiseconds = total_cs % 100
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centiseconds:02d}"


def write_ass_captions(segments: list[dict[str, Any]]) -> None:
    header = """[Script Info]
; Dynamic Hinglish captions for Rohan & Tarun podcast
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
WrapStyle: 2
Collisions: Normal
PlayDepth: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,52,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,4,0,2,80,80,60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header.rstrip(), ""]

    for segment in segments:
        if segment["type"] != "speech":
            continue

        chunks = chunk_words(segment["text"])
        if not chunks:
            continue

        chunk_count = len(chunks)
        segment_start = float(segment["start"])
        segment_duration = float(segment["duration"])

        for chunk_index, chunk in enumerate(chunks):
            start_seconds = segment_start + (
                segment_duration * chunk_index / chunk_count
            )
            end_seconds = segment_start + (
                segment_duration * (chunk_index + 1) / chunk_count
            )

            start_cs = round(start_seconds * 100)
            end_cs = round(end_seconds * 100)

            if end_cs <= start_cs:
                end_cs = start_cs + 1

            lines.append(
                "Dialogue: 0,"
                f"{ass_time_from_centiseconds(start_cs)},"
                f"{ass_time_from_centiseconds(end_cs)},"
                "Default,,0,0,0,,"
                f"{ass_escape(chunk)}"
            )

    CAPTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CAPTIONS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Parsing Rohan questions...")
    questions = parse_rohan_questions()
    print(f"      Found {len(questions)} question(s).")

    print("[1/3] Parsing Tarun answers...")
    answers = parse_tarun_answers()
    print(f"      Found {len(answers)} answer block(s).")

    segments, total_duration = build_timeline(questions, answers)

    timeline = {
        "fps": FPS,
        "width": VIDEO_WIDTH,
        "height": VIDEO_HEIGHT,
        "pause_duration": PAUSE_SECONDS,
        "total_duration": round(total_duration, 6),
        "segments": segments,
    }

    TIMELINE_PATH.write_text(
        json.dumps(timeline, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    write_ass_captions(segments)

    print(f"[done] Wrote {TIMELINE_PATH}")
    print(f"[done] Wrote {CAPTIONS_PATH}")
    print(f"[done] Total timeline duration: {total_duration:.3f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        raise
