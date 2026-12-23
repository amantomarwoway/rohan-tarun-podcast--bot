#!/usr/bin/env python3
"""
Step 1: Parse PDF/DOCX speech files (written in Devanagari by the user),
generate dual-voice local Kokoro-82M Hindi TTS audio (text used AS-IS,
no transliteration), measure exact durations with ffprobe, and build a
dynamic .ass subtitle file.

PDF extraction strategy (auto):
  1. PyMuPDF text layer  -> exact when PDF has a healthy ToUnicode map.
  2. Garbled? -> pdftotext (Poppler) text layer.
  3. Garbled? -> OCR with Tesseract (hin+eng) at 300 DPI.

Why OCR: some PDFs (e.g. Word exports with WinAnsi-tagged Devanagari fonts)
have a broken text layer. PyMuPDF then emits IPA garbage like "ɟ" "ɤ" "ɡ".
OCR reads the rendered page image, so it does not depend on the text layer.

Env override:
  PDF_EXTRACT_MODE=auto|pymupdf|poppler|ocr   (default: auto)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from docx import Document
from kokoro import KPipeline

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
TEMP_DIR = ROOT / "temp"
AUDIO_DIR = TEMP_DIR / "audio"
TIMELINE_PATH = TEMP_DIR / "timeline.json"
CAPTIONS_PATH = TEMP_DIR / "captions.ass"

ROHAN_DOCX = INPUT_DIR / "Rohan_Full_Speech.pdf"
TARUN_DOCX = INPUT_DIR / "Tarun_Full_Speech.pdf"

ROHAN_AVATAR = "input/rohan_avatar.png"
TARUN_AVATAR = "input/tarun_avatar.png"

VOICES = {
    "Rohan": {"voice": "hm_omega", "speed": 1.08},
    "Tarun": {"voice": "hm_psi", "speed": 0.93},
}

PAUSE_SECONDS = 0.5
FPS = 25
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080

_PIPELINE: KPipeline | None = None


# ---------------------------------------------------------------------------
# Speech file parsing (PDF + DOCX)
# ---------------------------------------------------------------------------

def _read_docx_paragraphs(path: Path) -> list[str]:
    document = Document(str(path))
    return [
        p.text.strip()
        for p in document.paragraphs
        if p.text and p.text.strip()
    ]


def _is_garbled(text: str) -> bool:
    """
    Detect a broken PDF text layer (WinAnsi-tagged Devanagari -> IPA garbage).
    Triggers on: IPA Extensions chars, private-use chars, U+FFFD, or a very
    low Devanagari ratio.
    """
    if not text or len(text) < 10:
        return False

    ipa = sum(1 for c in text if "\u0250" <= c <= "\u02AF")
    private = sum(1 for c in text if "\uE000" <= c <= "\uF8FF")
    if ipa > 0 or private > 0 or "\ufffd" in text:
        return True

    devanagari = sum(1 for c in text if "\u0900" <= c <= "\u097F")
    if len(text) > 40 and devanagari / len(text) < 0.35:
        return True

    return False


def _split_paragraphs(full_text: str, from_ocr: bool = False) -> list[str]:
    """
    Paragraph splitting:
      1. Blank-line blocks (\\n\\n) -> one paragraph per block.
      2. Otherwise -> one non-empty line per paragraph.
      3. OCR only: if no blank lines, merge wrapped lines into paragraphs
         (a paragraph closes on sentence-ending punctuation . ? ! । ” " ').
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", full_text) if b.strip()]

    if len(blocks) > 1:
        return [" ".join(b.split()) for b in blocks]

    lines = [ln.strip() for ln in full_text.split("\n") if ln.strip()]

    if from_ocr and lines:
        enders = ("।", "?", "!", ".", "”", '"', "'")
        merged: list[str] = []
        cur: list[str] = []
        for ln in lines:
            cur.append(ln)
            if ln.endswith(enders):
                merged.append(" ".join(" ".join(cur).split()))
                cur = []
        if cur:
            merged.append(" ".join(" ".join(cur).split()))
        return merged

    return [" ".join(ln.split()) for ln in lines]


def _extract_pymupdf(path: Path) -> str:
    import pymupdf
    out: list[str] = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            text = page.get_text("text") or ""
            if text.strip():
                out.append(text)
    return "\n".join(out)


def _extract_poppler(path: Path) -> str:
    try:
        result = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", "-layout", str(path), "-"],
            capture_output=True, text=True, timeout=180,
        )
    except Exception as exc:
        print(f"[pdf] poppler failed: {exc}", flush=True)
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout


def _extract_ocr(path: Path) -> str:
    import io
    import pymupdf
    import pytesseract
    from PIL import Image

    out: list[str] = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img, lang="hin+eng")
            if text.strip():
                out.append(text)
    return "\n".join(out)


def _read_pdf_paragraphs(path: Path) -> list[str]:
    mode = os.environ.get("PDF_EXTRACT_MODE", "auto").strip().lower()

    candidates: list[tuple[str, Any, bool]] = []
    if mode in ("auto", "pymupdf"):
        candidates.append(("pymupdf", _extract_pymupdf, False))
    if mode in ("auto", "poppler"):
        candidates.append(("poppler", _extract_poppler, False))
    if mode in ("auto", "ocr"):
        candidates.append(("ocr", _extract_ocr, True))

    for name, extractor, from_ocr in candidates:
        try:
            text = extractor(path)
        except Exception as exc:
            print(f"[pdf] {name} failed: {exc}", flush=True)
            continue

        if not text or not text.strip():
            print(f"[pdf] {name}: empty output", flush=True)
            continue

        if _is_garbled(text):
            print(f"[pdf] {name}: garbled text detected -> trying next method", flush=True)
            continue

        paragraphs = _split_paragraphs(text, from_ocr=from_ocr)
        print(f"[pdf] extracted via {name}: {len(paragraphs)} paragraph(s)", flush=True)
        if paragraphs:
            print(f"[pdf] first paragraph preview: {paragraphs[0][:120]}", flush=True)
        return paragraphs

    raise RuntimeError(
        "PDF text extraction failed: every method (PyMuPDF / pdftotext / OCR) "
        "returned garbled or empty text. Best fix: re-export the PDF from "
        "Google Docs / LibreOffice / Chrome (they store clean Devanagari "
        "clusters), or upload the DOCX version instead."
    )


def read_non_empty_paragraphs(file_path: Path) -> list[str]:
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        paragraphs = _read_pdf_paragraphs(file_path)
    elif suffix == ".docx":
        paragraphs = _read_docx_paragraphs(file_path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .pdf or .docx.")

    if not paragraphs:
        raise ValueError(f"No text found in {file_path}")

    return paragraphs


def parse_rohan_turns() -> list[str]:
    return read_non_empty_paragraphs(ROHAN_DOCX)


def parse_tarun_answers() -> list[str]:
    return read_non_empty_paragraphs(TARUN_DOCX)


# ---------------------------------------------------------------------------
# TTS text prep: AS-IS only (no transliteration, no replacements)
# ---------------------------------------------------------------------------

def _normalize_for_tts(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Kokoro TTS + ffprobe + WAV conversion
# ---------------------------------------------------------------------------

def _get_pipeline() -> KPipeline:
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    print("[kokoro] Loading KPipeline (Hindi, CPU)...", flush=True)
    try:
        _PIPELINE = KPipeline(
            lang_code="h",
            repo_id="hexgrad/Kokoro-82M",
            device="cpu",
        )
    except TypeError:
        _PIPELINE = KPipeline(
            lang_code="h",
            repo_id="hexgrad/Kokoro-82M",
        )
    print("[kokoro] Pipeline loaded.", flush=True)
    return _PIPELINE


def _to_numpy(audio: Any) -> np.ndarray:
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def _run_ffmpeg(command: list[str], label: str) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed ({label})\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


def _wav_to_mp3_and_16k(src_wav: Path, mp3_path: Path, wav16_path: Path) -> None:
    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_wav),
            "-ar", "44100", "-ac", "2",
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(mp3_path),
        ],
        label="kokoro_to_mp3",
    )
    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_wav),
            "-ar", "16000", "-ac", "1",
            "-c:a", "pcm_s16le",
            str(wav16_path),
        ],
        label="kokoro_to_wav16k",
    )


def synthesize_tts(
    text: str,
    voice: str,
    speed: float,
    mp3_path: Path,
    wav_path: Path,
) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for attempt in range(1, 3):
        tmp_wav = mp3_path.with_suffix(".kokoro.tmp.wav")
        try:
            for p in (tmp_wav, mp3_path, wav_path):
                if p.exists():
                    p.unlink()

            print(
                f"[kokoro] voice={voice} speed={speed} chars={len(text)} attempt={attempt}",
                flush=True,
            )

            pipeline = _get_pipeline()
            chunks: list[np.ndarray] = []
            for _, _, audio in pipeline(text, voice=voice, speed=speed):
                arr = _to_numpy(audio)
                if arr.size:
                    chunks.append(arr)

            if not chunks:
                raise RuntimeError("Kokoro returned no audio chunks.")

            full_audio = np.concatenate(chunks).astype(np.float32)
            sf.write(str(tmp_wav), full_audio, 24000)

            _wav_to_mp3_and_16k(tmp_wav, mp3_path, wav_path)

            if (
                mp3_path.exists() and mp3_path.stat().st_size > 100
                and wav_path.exists()
            ):
                tmp_wav.unlink(missing_ok=True)
                return

            raise RuntimeError("Kokoro produced no usable output files.")

        except Exception as exc:
            last_error = exc
            print(f"[warn] Kokoro attempt {attempt} failed: {exc}", flush=True)
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)
            if attempt < 2:
                time.sleep(2)

    raise RuntimeError(f"Kokoro TTS failed after 2 attempts: {last_error}")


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

    tts_text = _normalize_for_tts(text)

    print(
        f"[tts] {speaker} {role} turn {turn_id} "
        f"(voice={voice_config['voice']}, speed={voice_config['speed']})",
        flush=True,
    )
    print(
        f"      text: {tts_text[:100]}{'...' if len(tts_text) > 100 else ''}",
        flush=True,
    )

    synthesize_tts(
        text=tts_text,
        voice=voice_config["voice"],
        speed=voice_config["speed"],
        mp3_path=mp3_path,
        wav_path=wav_path,
    )

    duration = probe_duration(mp3_path)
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

    for turn_id in range(1, pair_count + 1):
        add_speech("Rohan", "question", questions[turn_id - 1], turn_id)
        add_pause(turn_id)
        add_speech("Tarun", "answer", answers[turn_id - 1], turn_id)
        add_pause(turn_id)

    for i, q in enumerate(questions[pair_count:]):
        turn_id = pair_count + i + 1
        add_speech("Rohan", "question", q, turn_id)
        add_pause(turn_id)

    for i, a in enumerate(answers[pair_count:]):
        turn_id = pair_count + i + 1
        add_speech("Tarun", "answer", a, turn_id)
        add_pause(turn_id)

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
; Dynamic captions for Rohan & Tarun podcast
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

    print("[1/3] Parsing Rohan turns...", flush=True)
    questions = parse_rohan_turns()
    print(f"      Rohan: {len(questions)} turn(s).", flush=True)

    print("[1/3] Parsing Tarun answers...", flush=True)
    answers = parse_tarun_answers()
    print(f"      Tarun: {len(answers)} answer(s).", flush=True)

    if len(questions) != len(answers):
        print(
            f"[warn] Turn count mismatch: Rohan={len(questions)}, Tarun={len(answers)}. "
            f"Common {min(len(questions), len(answers))} pairs alternating chalenge, "
            f"extra turns SOLO ke roop me add honge.",
            flush=True,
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
        "tts_engine": "kokoro-82m",
        "voices": {k: v["voice"] for k, v in VOICES.items()},
        "transliteration": "disabled (text used as-is)",
        "pdf_extract_mode": os.environ.get("PDF_EXTRACT_MODE", "auto"),
    }

    TIMELINE_PATH.write_text(json.dumps(timeline, indent=2, ensure_ascii=False), encoding="utf-8")
    write_ass_captions(segments)

    print(f"[done] Wrote {TIMELINE_PATH}", flush=True)
    print(f"[done] Wrote {CAPTIONS_PATH}", flush=True)
    print(f"[done] Total timeline duration: {total_duration:.3f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        raise
