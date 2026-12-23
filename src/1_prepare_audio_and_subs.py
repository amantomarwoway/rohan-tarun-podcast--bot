#!/usr/bin/env python3
"""
Step 1: Parse DOCX files, transliterate Hinglish -> Devanagari for TTS,
generate dual-voice Edge TTS audio, measure exact durations with ffprobe,
and build a dynamic Hinglish .ass subtitle file.

Podcast mode (dynamic):
- 1 non-empty paragraph = 1 speaker turn.
- Rohan aur Tarun ke paragraph counts mismatch ho sakte hain.
- Common pairs alternating chalti hain (Rohan -> pause -> Tarun -> pause).
- Jo extra turns bachte hain (kisi bhi speaker ke), wo SOLO turns ban jaate hain
  (active speaker bolta hai, doosra listener mode me rehta hai).
- Koi word drop ya alter nahi hota.
"""

from __future__ import annotations

import asyncio
import json
import os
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

VOICE = "hi-IN-MadhurNeural"
VOICES = {
    "Rohan": {"voice": VOICE, "rate": "+8%", "pitch": "+7Hz"},
    "Tarun": {"voice": VOICE, "rate": "-7%", "pitch": "-9Hz"},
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
        p.text.strip()
        for p in document.paragraphs
        if p.text and p.text.strip()
    ]

    if not paragraphs:
        raise ValueError(f"No text found in {docx_path}")

    return paragraphs


def parse_rohan_turns() -> list[str]:
    """1 non-empty paragraph = 1 Rohan turn (question ya statement, dono chalega)."""
    return read_non_empty_paragraphs(ROHAN_DOCX)


def parse_tarun_answers() -> list[str]:
    """1 non-empty paragraph = 1 Tarun answer (multi-sentence chalega)."""
    return read_non_empty_paragraphs(TARUN_DOCX)


# ---------------------------------------------------------------------------
# Smart phonetic transliteration (dictionary + morphology based)
# ---------------------------------------------------------------------------

_ENGLISH_DICT: set[str] = set()
_DICT_LOADED = False


def _load_english_dict() -> None:
    """Load system English dictionary (~100k words) once."""
    global _ENGLISH_DICT, _DICT_LOADED
    if _DICT_LOADED:
        return
    _DICT_LOADED = True

    paths = [
        "/usr/share/dict/words",
        "/usr/share/dict/american-english",
        "/usr/share/dict/british-english",
    ]
    for path in paths:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    _ENGLISH_DICT = {line.strip().lower() for line in f if line.strip()}
                print(f"[dict] Loaded {len(_ENGLISH_DICT)} English words from {path}", flush=True)
                return
            except Exception as exc:
                print(f"[warn] Failed to read {path}: {exc}", flush=True)
    print("[warn] No English dictionary found; using heuristics only", flush=True)


# FIXED list: very common Hinglish words that ALSO exist in English dict.
# These should ALWAYS transliterate to Devanagari. Never needs updating.
HINGLISH_FORCE_TRANSLITERATE = {
    "main", "is", "to", "ke", "ki", "ka", "ko", "se",
    "hai", "hain", "ho", "tha", "thi", "the",
    "hum", "tum", "aap", "us", "un", "in",
    "ab", "tab", "jab", "par", "per", "or",
    "ek", "do", "teen", "char", "paanch", "chhah", "saat", "aath", "nau", "das",
    "din", "raat", "naam", "kaam", "baat", "ghar",
    "log", "bhai", "yaar", "dost", "behen", "maa",
    "aur", "bhi", "hi", "toh",
    "kya", "kyun", "kyon", "kaise", "kab", "kahan", "kaun", "kitna", "kitne",
    "kar", "karo", "karna", "karta", "karti", "karte", "karen",
    "raha", "rahi", "rahe", "gaya", "gayi", "gaye",
    "mera", "meri", "mere", "tera", "teri", "tere", "apna", "apni", "apne",
    "yeh", "ye", "wo", "woh", "vah", "yah", "yahi", "wahi",
    "sab", "sabhi", "kuch", "kuchh", "koi", "koyi",
    "lekin", "magar", "phir", "fir",
    "accha", "acha", "achha", "theek", "thik", "sahi", "galat",
    "bahut", "bohot", "bohat", "zyada", "kam", "thoda", "thodi", "thode",
    "chahiye", "chahta", "chahti", "chahte",
    "sakta", "sakti", "sakte", "de", "dena", "lena", "le", "lo",
    "ja", "jao", "jana", "aa", "aao", "aana",
    "bata", "batao", "batana", "suno", "sunao", "dekho", "socho", "bolo",
    "samajh", "samjha", "samjho",
    "hoga", "hogi", "honge", "hua", "hui", "hue",
    "matlab", "yaani", "waise", "wese", "waisa", "waisi",
    "kaafi", "kafi", "bilkul", "zaroor", "shayad", "pakka",
    "yahaan", "wahan", "idhar", "udhar",
    "andar", "bahar", "upar", "neeche", "niche",
    "saath", "bina", "liye", "vaaste",
    "jaldi", "der", "abhi", "turant",
    "naya", "nayi", "naye", "purana", "purani", "purane",
    "bada", "badi", "bade", "chhota", "chhoti", "chhote",
    "paisa", "paise", "rupaye",
}


def _is_english_word(word: str) -> bool:
    """Dictionary + morphology based detection. True = keep as Latin (English)."""
    if not word:
        return True

    # Numbers, percentages, ordinals, currency, times - always as-is.
    if re.search(r"\d", word):
        return True

    # Strip surrounding punctuation, keep internal apostrophes.
    stripped = word.strip(".,!?;:'\"()[]{}—–-")
    if not stripped:
        return True

    key = stripped.lower()

    # Common Hinglish words that look English - force transliterate.
    if key in HINGLISH_FORCE_TRANSLITERATE:
        return False

    # Dictionary check (as-is, then without apostrophes).
    if key in _ENGLISH_DICT:
        return True
    no_apos = re.sub(r"[^a-z]", "", key)
    if no_apos and no_apos in _ENGLISH_DICT:
        return True

    # English morphology suffixes.
    if len(no_apos) >= 4 and no_apos.endswith((
        "tion", "sion", "ment", "ness", "ity", "ism", "ist",
        "ive", "ous", "ful", "less", "able", "ible", "ical", "ally",
        "ing", "ings", "ed", "ly",
    )):
        return True

    # Short ALL-CAPS acronyms: AI, CEO, CTO, USA, KYC, GST, etc.
    if 2 <= len(stripped) <= 5 and stripped.isupper() and stripped.isalpha():
        return True

    # camelCase / PascalCase brand names: YouTube, LinkedIn, iPhone.
    if len(stripped) > 1 and any(c.isupper() for c in stripped[1:]) and stripped[0].isalpha():
        return True

    return False


def to_devanagari(text: str) -> str:
    """
    Transliterate ONLY pure-Hinglish words to Devanagari for TTS accuracy.
    English words, acronyms, brand names, numbers and percentages stay
    in Latin script - Edge TTS hi-IN voice reads them naturally.
    """
    _load_english_dict()

    try:
        parts: list[str] = []
        for token in re.split(r"(\s+)", text):
            if not token.strip():
                parts.append(token)
                continue

            m = re.match(
                r"^([^\w\u0900-\u097F]*)(.*?)([^\w\u0900-\u097F]*)$",
                token,
                re.UNICODE,
            )
            lead, core, trail = m.groups() if m else ("", token, "")

            if not core:
                parts.append(token)
                continue

            # Already Devanagari - keep.
            if re.search(r"[\u0900-\u097F]", core):
                parts.append(token)
                continue

            # Digits - keep.
            if re.search(r"\d", core):
                parts.append(token)
                continue

            # English word - keep.
            if _is_english_word(core):
                parts.append(token)
                continue

            # Pure Hinglish - transliterate.
            try:
                trans = transliterate(core, sanscript.ITRANS, sanscript.DEVANAGARI)
                parts.append(f"{lead}{trans}{trail}")
            except Exception:
                parts.append(token)

        return "".join(parts)

    except Exception as exc:
        print(f"[warn] Devanagari transliteration failed; using original text. {exc}")
        return text


# ---------------------------------------------------------------------------
# TTS + ffprobe + WAV conversion
# ---------------------------------------------------------------------------

async def _edge_tts_save(text: str, voice: str, rate: str, pitch: str, output_path: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(str(output_path))


def synthesize_tts(text: str, voice: str, rate: str, pitch: str, output_path: Path) -> None:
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
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {media_path}\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
        )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"Could not parse ffprobe duration for {media_path}: {result.stdout!r}") from exc
    if duration <= 0:
        raise RuntimeError(f"Invalid duration for {media_path}: {duration}")
    return duration


def convert_to_wav(mp3_path: Path, wav_path: Path) -> None:
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(mp3_path),
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"WAV conversion failed for {mp3_path}\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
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

    print(f"[tts] {speaker} {role} turn {turn_id} ({voice_config['rate']}, {voice_config['pitch']})")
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


def make_pause_segment(index: int, turn_id: int, start: float, duration: float) -> dict[str, Any]:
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
    """
    Dynamic timeline:
      1. Common pairs: Rohan -> pause -> Tarun -> pause
      2. Extra Rohan turns: solo Rohan (Tarun listening)
      3. Extra Tarun turns: solo Tarun (Rohan listening)
      4. Trailing pause strip kar diya jaata hai
    """
    segments: list[dict[str, Any]] = []
    cursor = 0.0

    def add_speech(speaker: str, role: str, text: str, turn_id: int) -> None:
        nonlocal cursor
        seg = make_speech_segment(
            index=len(segments),
            turn_id=turn_id,
            speaker=speaker,
            role=role,
            text=text,
            start=cursor,
        )
        segments.append(seg)
        cursor = seg["end"]

    def add_pause(turn_id: int) -> None:
        nonlocal cursor
        seg = make_pause_segment(
            index=len(segments),
            turn_id=turn_id,
            start=cursor,
            duration=PAUSE_SECONDS,
        )
        segments.append(seg)
        cursor = seg["end"]

    pair_count = min(len(questions), len(answers))

    # 1. Common pairs
    for turn_id in range(1, pair_count + 1):
        add_speech("Rohan", "question", questions[turn_id - 1], turn_id)
        add_pause(turn_id)
        add_speech("Tarun", "answer", answers[turn_id - 1], turn_id)
        add_pause(turn_id)

    # 2. Extra Rohan turns (solo)
    for i, q in enumerate(questions[pair_count:]):
        turn_id = pair_count + i + 1
        add_speech("Rohan", "question", q, turn_id)
        add_pause(turn_id)

    # 3. Extra Tarun turns (solo)
    for i, a in enumerate(answers[pair_count:]):
        turn_id = pair_count + i + 1
        add_speech("Tarun", "answer", a, turn_id)
        add_pause(turn_id)

    # 4. Trailing pause remove
    if segments and segments[-1]["type"] == "pause":
        segments.pop()
        cursor = segments[-1]["end"]

    return segments, cursor


# ---------------------------------------------------------------------------
# ASS captions
# ---------------------------------------------------------------------------

def chunk_words(text: str, max_words: int = 5) -> list[str]:
    words = re.findall(r"\S+", " ".join(text.split()))
    if not words:
        return []
    chunks: list[str] = []
    for start in range(0, len(words), max_words):
        chunks.append(" ".join(words[start : start + max_words]))
    if len(chunks) > 1 and len(chunks[-1].split()) < 4:
        last_chunk = chunks.pop()
        chunks[-1] = f"{chunks[-1]} {last_chunk}"
    return chunks


def ass_escape(text: str) -> str:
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
            start_seconds = segment_start + (segment_duration * chunk_index / chunk_count)
            end_seconds = segment_start + (segment_duration * (chunk_index + 1) / chunk_count)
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

    print("[1/3] Parsing Rohan turns...")
    questions = parse_rohan_turns()
    print(f"      Rohan: {len(questions)} turn(s).")

    print("[1/3] Parsing Tarun answers...")
    answers = parse_tarun_answers()
    print(f"      Tarun: {len(answers)} answer(s).")

    if len(questions) != len(answers):
        print(
            f"[warn] Turn count mismatch: Rohan={len(questions)}, Tarun={len(answers)}. "
            f"Common {min(len(questions), len(answers))} pairs alternating chalenge, "
            f"extra turns SOLO ke roop me add honge (koi word drop nahi hoga)."
        )

    segments, total_duration = build_timeline(questions, answers)

    timeline = {
        "fps": FPS,
        "width": VIDEO_WIDTH,
        "height": VIDEO_HEIGHT,
        "pause_duration": PAUSE_SECONDS,
        "total_duration": round(total_duration, 6),
        "segments": segments,
        "counts": {
            "rohan_turns": len(questions),
            "tarun_answers": len(answers),
            "paired": min(len(questions), len(answers)),
            "solo_rohan": max(0, len(questions) - len(answers)),
            "solo_tarun": max(0, len(answers) - len(questions)),
        },
    }

    TIMELINE_PATH.write_text(json.dumps(timeline, indent=2, ensure_ascii=False), encoding="utf-8")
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
