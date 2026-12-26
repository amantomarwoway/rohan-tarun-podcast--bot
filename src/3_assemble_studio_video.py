#!/usr/bin/env python3
"""Assemble studio background, speaker lip-sync and TV image overlays."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
TEMP_DIR = ROOT / "temp"

SEGMENT_DIR = TEMP_DIR / "segments"
TIMELINE_PATH = TEMP_DIR / "timeline.json"

STUDIO_BG = INPUT_DIR / "studio_bg.jpg"

OUTPUT_DIR = ROOT / "output"
FINAL_OUTPUT = OUTPUT_DIR / "final_podcast.mp4"

CONCAT_LIST = TEMP_DIR / "concat.txt"

FPS = 25
WIDTH = 2048
HEIGHT = 1156

# Must exactly match Step 2 face crop coordinates.
FACE_REGIONS = {
    0: (370, 335, 720, 680),
    1: (1410, 335, 1770, 680),
}

# Updated TV display area for the supplied studio image.
TV_X = 680
TV_Y = 265
TV_W = 740
TV_H = 395


def log(message: str) -> None:
    print(message, flush=True)


def run_ffmpeg(
    command: list[str],
    label: str,
    timeout: int = 1800,
) -> None:
    log(f"[ffmpeg] {label}")

    log(
        "[cmd] "
        + " ".join(shlex.quote(part) for part in command)
    )

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"FFmpeg timed out during {label} after {timeout}s."
        ) from exc

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed during {label} "
            f"(exit={result.returncode})\n"
            f"STDOUT:\n{result.stdout[-4000:]}\n"
            f"STDERR:\n{result.stderr[-8000:]}"
        )


def validate_inputs(timeline: dict) -> None:
    if not STUDIO_BG.is_file():
        raise FileNotFoundError(
            f"Studio background missing: {STUDIO_BG}"
        )

    if not timeline.get("segments"):
        raise ValueError("Timeline contains no segments.")

    if len(timeline.get("speakers", [])) != 2:
        raise ValueError(
            "Timeline must contain exactly two speakers."
        )

    for segment in timeline["segments"]:
        if segment.get("type") != "speech":
            continue

        audio_path = ROOT / segment["audio_mp3"]
        lip_path = ROOT / segment.get("lipsync_video", "")

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Speech audio missing: {audio_path}"
            )

        if not lip_path.is_file():
            raise FileNotFoundError(
                f"Lip-sync video missing: {lip_path}. "
                "Run Step 2 first."
            )


def build_pause_segment(
    segment: dict,
    output_path: Path,
) -> None:
    duration = float(segment["duration"])

    command = [
        "ffmpeg", "-y",
        "-hide_banner", "-loglevel", "error",

        "-loop", "1",
        "-framerate", str(FPS),
        "-i", str(STUDIO_BG),

        "-f", "lavfi",
        "-t", f"{duration:.6f}",
        "-i", "anullsrc=r=44100:cl=stereo",

        "-filter_complex",
        (
            f"[0:v]scale={WIDTH}:{HEIGHT},setsar=1,"
            f"fps={FPS},trim=duration={duration:.6f},"
            "setpts=PTS-STARTPTS[v];"
            f"[1:a]atrim=duration={duration:.6f},"
            "asetpts=PTS-STARTPTS[a]"
        ),

        "-map", "[v]",
        "-map", "[a]",

        "-t", f"{duration:.6f}",
        "-r", str(FPS),

        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",

        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-ac", "2",

        "-movflags", "+faststart",
        str(output_path),
    ]

    run_ffmpeg(
        command,
        f"pause segment {segment['index']}",
    )


def build_speech_segment(
    segment: dict,
    output_path: Path,
) -> None:
    index = int(segment["index"])
    slot = int(segment["speaker_slot"])
    duration = float(segment["duration"])

    if slot not in FACE_REGIONS:
        raise ValueError(
            f"Unsupported speaker slot: {slot}"
        )

    x1, y1, x2, y2 = FACE_REGIONS[slot]

    face_width = x2 - x1
    face_height = y2 - y1

    audio_path = ROOT / segment["audio_mp3"]
    lip_path = ROOT / segment["lipsync_video"]

    command = [
        "ffmpeg", "-y",
        "-hide_banner", "-loglevel", "error",

        "-loop", "1",
        "-framerate", str(FPS),
        "-i", str(STUDIO_BG),

        "-i", str(audio_path),
        "-i", str(lip_path),
    ]

    # Keep every valid audio-selected sticker; display them sequentially on the TV.
    asset_paths = []
    for asset in segment.get("assets", []):
        candidate = ROOT / asset.get("path", "")
        if candidate.is_file() and candidate.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp"
        }:
            asset_paths.append(candidate)

    for asset_path in asset_paths:
        command.extend([
            "-loop", "1",
            "-framerate", str(FPS),
            "-i", str(asset_path),
        ])

    has_assets = bool(asset_paths)

    filters = []

    filters.append(
        f"[0:v]scale={WIDTH}:{HEIGHT},setsar=1,"
        f"fps={FPS},trim=duration={duration:.6f},"
        "setpts=PTS-STARTPTS[base]"
    )

    filters.append(
        f"[2:v]fps={FPS},"
        f"scale={face_width}:{face_height},"
        f"trim=duration={duration:.6f},"
        "setpts=PTS-STARTPTS[face]"
    )

    # Replace only the active character's face region.
    filters.append(
        f"[base][face]overlay="
        f"x={x1}:y={y1}:"
        "eof_action=pass:shortest=0[withface]"
    )

    if has_assets:
        current_video = "withface"
        display_duration = duration / len(asset_paths)

        for asset_index, asset_path in enumerate(asset_paths):
            input_index = 3 + asset_index
            start_time = asset_index * display_duration
            end_time = (
                duration
                if asset_index == len(asset_paths) - 1
                else (asset_index + 1) * display_duration
            )
            slot_duration = max(0.01, end_time - start_time)
            fade_duration = min(0.45, max(0.10, slot_duration / 4))
            fade_out_start = max(0.0, slot_duration - fade_duration)

            asset_label = f"sticker{asset_index}"
            output_label = (
                "vout"
                if asset_index == len(asset_paths) - 1
                else f"withsticker{asset_index}"
            )

            filters.append(
                f"[{input_index}:v]scale={TV_W}:{TV_H}:"
                "force_original_aspect_ratio=decrease,"
                f"pad={TV_W}:{TV_H}:(ow-iw)/2:(oh-ih)/2:"
                "color=black@0,"
                "format=rgba,"
                f"fade=t=in:st=0:d={fade_duration:.3f}:alpha=1,"
                f"fade=t=out:st={fade_out_start:.3f}:"
                f"d={fade_duration:.3f}:alpha=1,"
                f"trim=duration={slot_duration:.6f},"
                f"setpts=PTS-STARTPTS+{start_time:.6f}/TB[{asset_label}]"
            )

            filters.append(
                f"[{current_video}][{asset_label}]overlay="
                f"x={TV_X}:y={TV_Y}:"
                f"eof_action=pass:shortest=0:"
                f"enable='between(t,{start_time:.6f},{end_time:.6f})'"
                f"[{output_label}]"
            )

            current_video = output_label

    else:
        filters.append(
            "[withface]null[vout]"
        )

    filters.append(
        "[1:a]aresample=44100:async=1:first_pts=0,"
        "aformat=channel_layouts=stereo,"
        "apad=pad_dur=1,"
        f"atrim=duration={duration:.6f},"
        "asetpts=PTS-STARTPTS[aout]"
    )

    command.extend([
        "-filter_complex",
        ";".join(filters),

        "-map", "[vout]",
        "-map", "[aout]",

        "-t", f"{duration:.6f}",
        "-r", str(FPS),

        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",

        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-ac", "2",

        "-movflags", "+faststart",
        str(output_path),
    ])

    run_ffmpeg(
        command,
        f"speech segment {index}",
    )


def concatenate_segments(
    segment_paths: list[Path],
) -> None:
    if not segment_paths:
        raise RuntimeError(
            "No rendered segments available."
        )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    lines = []

    for path in segment_paths:
        escaped = str(path.resolve()).replace(
            "'",
            "'\\''"
        )
        lines.append(f"file '{escaped}'")

    CONCAT_LIST.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        "ffmpeg", "-y",
        "-hide_banner", "-loglevel", "error",

        "-f", "concat",
        "-safe", "0",
        "-i", str(CONCAT_LIST),

        "-c", "copy",
        "-movflags", "+faststart",
        str(FINAL_OUTPUT),
    ]

    run_ffmpeg(
        command,
        "final video concatenation",
        timeout=3600,
    )


def validate_output(
    expected_duration: float,
) -> None:
    if (
        not FINAL_OUTPUT.is_file()
        or FINAL_OUTPUT.stat().st_size == 0
    ):
        raise RuntimeError(
            "Final MP4 was not created or is empty."
        )

    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,width,height",
            "-of", "json",
            str(FINAL_OUTPUT),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Final video validation failed: {result.stderr}"
        )

    data = json.loads(result.stdout)

    actual_duration = float(
        data.get("format", {}).get("duration", 0)
    )

    streams = data.get("streams", [])

    if actual_duration < expected_duration - 2:
        raise RuntimeError(
            f"Final video is shorter than expected: "
            f"{actual_duration:.2f}s / "
            f"{expected_duration:.2f}s"
        )

    if not any(
        stream.get("codec_type") == "video"
        for stream in streams
    ):
        raise RuntimeError(
            "Final MP4 has no video stream."
        )

    if not any(
        stream.get("codec_type") == "audio"
        for stream in streams
    ):
        raise RuntimeError(
            "Final MP4 has no audio stream."
        )

    log(
        f"[validate] duration={actual_duration:.2f}s "
        f"size={FINAL_OUTPUT.stat().st_size / 1024 / 1024:.2f} MB"
    )


def main() -> None:
    if not TIMELINE_PATH.is_file():
        raise FileNotFoundError(
            f"Timeline missing: {TIMELINE_PATH}"
        )

    timeline = json.loads(
        TIMELINE_PATH.read_text(encoding="utf-8")
    )

    validate_inputs(timeline)

    # Remove only generated segment files from the previous run.
    if SEGMENT_DIR.exists():
        shutil.rmtree(SEGMENT_DIR)

    SEGMENT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    segment_paths = []
    segments = timeline["segments"]

    for position, segment in enumerate(
        segments,
        start=1,
    ):
        segment_type = segment.get("type")
        index = int(segment["index"])

        output_path = (
            SEGMENT_DIR
            / f"segment_{index:04d}.mp4"
        )

        log(
            f"[render] {position}/{len(segments)} "
            f"type={segment_type} index={index}"
        )

        if segment_type == "pause":
            build_pause_segment(
                segment,
                output_path,
            )

        elif segment_type == "speech":
            build_speech_segment(
                segment,
                output_path,
            )

        else:
            raise ValueError(
                f"Unknown segment type: {segment_type}"
            )

        if (
            not output_path.is_file()
            or output_path.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Rendered segment is empty: {output_path}"
            )

        segment_paths.append(output_path)

    concatenate_segments(segment_paths)

    validate_output(
        float(timeline["total_duration"])
    )

    log(
        f"[done] Final podcast: {FINAL_OUTPUT}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"[fatal] {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
