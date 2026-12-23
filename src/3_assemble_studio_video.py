#!/usr/bin/env python3
"""
Step 3: Create studio card overlays with Pillow, composite active and inactive
speakers over studio_bg.jpg, apply dynamic zoom, dimming, persona-specific
audio mastering, concat all segments, and burn Hinglish .ass captions.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
TEMP_DIR = ROOT / "temp"

TIMELINE_PATH = TEMP_DIR / "timeline.json"
CAPTIONS_PATH = TEMP_DIR / "captions.ass"
OVERLAY_DIR = TEMP_DIR / "overlays"
SEGMENT_DIR = TEMP_DIR / "segments"
LIPSYNC_DIR = TEMP_DIR / "lipsync"
CONCAT_LIST_PATH = TEMP_DIR / "concat.txt"
CONCAT_VIDEO_PATH = TEMP_DIR / "concatenated.mp4"
PAUSE_VIDEO_PATH = TEMP_DIR / "pause_05s.mp4"

OUTPUT_DIR = ROOT / "output"
FINAL_OUTPUT_PATH = OUTPUT_DIR / "final_podcast.mp4"

STUDIO_BG = INPUT_DIR / "studio_bg.jpg"
ROHAN_AVATAR = INPUT_DIR / "rohan_avatar.png"
TARUN_AVATAR = INPUT_DIR / "tarun_avatar.png"

FPS = 25
WIDTH = 1920
HEIGHT = 1080
CARD_SIZE = 600

ROHAN_CARD_BOX = (180, 220, 780, 820)
TARUN_CARD_BOX = (1140, 220, 1740, 820)

ROHAN_CARD_X = 180
TARUN_CARD_X = 1140
CARD_Y = 220

CYAN = (0, 220, 255)
GOLD = (255, 190, 0)
MUTED = (95, 105, 125)

ROHAN_EQ = (
    "equalizer=f=3000:t=q:w=1.5:g=3,"
    "acompressor=threshold=-18dB:ratio=3:attack=5:release=50"
)

TARUN_EQ = (
    "equalizer=f=100:t=q:w=1:g=5,"
    "acompressor=threshold=-16dB:ratio=3.5:attack=10:release=80"
)


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def run_ffmpeg(command: list[str], cwd: Path | None = None) -> None:
    print("[ffmpeg]", " ".join(str(part) for part in command))
    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg failed.\n"
            f"COMMAND: {' '.join(str(part) for part in command)}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
    ]

    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue

    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Pillow studio overlays
# ---------------------------------------------------------------------------

def draw_card_border(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    rgb: tuple[int, int, int],
    active: bool,
) -> None:
    if active:
        # Layered glow, then a crisp inner border.
        for width, alpha in ((28, 35), (20, 65), (12, 120), (6, 255)):
            draw.rounded_rectangle(
                box,
                radius=36,
                outline=rgb + (alpha,),
                width=width,
            )
    else:
        draw.rounded_rectangle(
            box,
            radius=36,
            outline=rgb + (180,),
            width=7,
        )


def draw_nameplate(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    top_y: int,
    text: str,
    accent: tuple[int, int, int],
    active: bool,
) -> None:
    plate_width = 460
    plate_height = 54

    left = center_x - plate_width // 2
    right = left + plate_width
    top = top_y
    bottom = top + plate_height

    outline = accent if active else MUTED

    draw.rounded_rectangle(
        (left, top, right, bottom),
        radius=16,
        fill=(7, 11, 18, 238),
        outline=outline + (220,),
        width=2,
    )

    draw.text(
        (center_x, top + plate_height // 2 - 1),
        text,
        font=load_font(24),
        fill=(245, 247, 255, 255),
        anchor="mm",
    )


def build_overlay(active_speaker: str | None, output_path: Path) -> None:
    image = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    rohan_active = active_speaker == "Rohan"
    tarun_active = active_speaker == "Tarun"

    draw_card_border(
        draw,
        ROHAN_CARD_BOX,
        CYAN if rohan_active else MUTED,
        rohan_active,
    )
    draw_card_border(
        draw,
        TARUN_CARD_BOX,
        GOLD if tarun_active else MUTED,
        tarun_active,
    )

    draw_nameplate(
        draw,
        480,
        836,
        "ROHAN  •  Questioner",
        CYAN,
        rohan_active,
    )
    draw_nameplate(
        draw,
        1440,
        836,
        "TARUN  •  Mentor",
        GOLD,
        tarun_active,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")


def create_overlays() -> dict[str, Path]:
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

    overlays = {
        "Rohan": OVERLAY_DIR / "frame_rohan.png",
        "Tarun": OVERLAY_DIR / "frame_tarun.png",
        "pause": OVERLAY_DIR / "frame_pause.png",
    }

    build_overlay("Rohan", overlays["Rohan"])
    build_overlay("Tarun", overlays["Tarun"])
    build_overlay(None, overlays["pause"])

    return overlays


# ---------------------------------------------------------------------------
# Pause segment
# ---------------------------------------------------------------------------

def build_pause_segment(
    output_path: Path,
    overlay_path: Path,
    duration: float,
) -> None:
    filter_complex = (
        "[0:v]scale=1920:1080,setsar=1[bg];"
        "[1:v]scale=600:600:force_original_aspect_ratio=increase,"
        "crop=600:600,eq=brightness=-0.08[rohan];"
        "[2:v]scale=600:600:force_original_aspect_ratio=increase,"
        "crop=600:600,eq=brightness=-0.08[tarun];"
        "[bg][rohan]overlay=x=180:y=220[bg1];"
        "[bg1][tarun]overlay=x=1140:y=220[bg2];"
        "[bg2][3:v]overlay=0:0[outv];"
        "[4:a]anull[outa]"
    )

    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(STUDIO_BG),
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(ROHAN_AVATAR),
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(TARUN_AVATAR),
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(overlay_path),
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=44100:cl=stereo",
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-map",
        "[outa]",
        "-t",
        f"{duration:.6f}",
        "-r",
        str(FPS),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-max_muxing_queue_size",
        "2048",
        str(output_path),
    ]

    run_ffmpeg(command)


# ---------------------------------------------------------------------------
# Speech segment
# ---------------------------------------------------------------------------

def build_speech_segment(
    segment: dict[str, Any],
    overlay_path: Path,
    output_path: Path,
) -> None:
    index = int(segment["index"])
    speaker = segment["speaker"]
    duration = float(segment["duration"])

    lip_path = (
        LIPSYNC_DIR
        / f"lip_{index:03d}_{speaker.lower()}.mp4"
    )
    audio_path = ROOT / segment["audio_mp3"]

    if not lip_path.exists():
        raise FileNotFoundError(f"Lip-sync clip not found: {lip_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    if speaker == "Rohan":
        active_x = ROHAN_CARD_X
        inactive_x = TARUN_CARD_X
        inactive_avatar = TARUN_AVATAR
        audio_eq = ROHAN_EQ
    elif speaker == "Tarun":
        active_x = TARUN_CARD_X
        inactive_x = ROHAN_CARD_X
        inactive_avatar = ROHAN_AVATAR
        audio_eq = TARUN_EQ
    else:
        raise ValueError(f"Unsupported speaker: {speaker}")

    active_filter = (
        "setpts=PTS-STARTPTS,"
        "fps=25,"
        "scale=600:600:force_original_aspect_ratio=increase,"
        "crop=600:600,"
        "scale='600+36*min(t/1.5,1)':'600+36*min(t/1.5,1)':eval=frame,"
        "crop=600:600,"
        "tpad=stop_mode=clone:stop_duration=5,"
        f"trim=duration={duration:.6f},"
        "setpts=PTS-STARTPTS"
    )

    inactive_filter = (
        "scale=600:600:force_original_aspect_ratio=increase,"
        "crop=600:600,"
        "eq=brightness=-0.16"
    )

    filter_complex = (
        "[0:v]scale=1920:1080,setsar=1[bg];"
        f"[1:v]{active_filter}[active];"
        f"[2:v]{inactive_filter}[inactive];"
        f"[bg][inactive]overlay=x={inactive_x}:y={CARD_Y}[bg1];"
        f"[bg1][active]overlay=x={active_x}:y={CARD_Y}[bg2];"
        "[bg2][3:v]overlay=0:0[outv];"
        "[4:a]aresample=44100:async=1:first_pts=0,"
        "aformat=channel_layouts=stereo,"
        f"{audio_eq},"
        "apad=pad_dur=1,"
        f"atrim=duration={duration:.6f},"
        "asetpts=PTS-STARTPTS[outa]"
    )

    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(STUDIO_BG),
        "-i",
        str(lip_path),
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(inactive_avatar),
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(overlay_path),
        "-i",
        str(audio_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-map",
        "[outa]",
        "-t",
        f"{duration:.6f}",
        "-r",
        str(FPS),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-max_muxing_queue_size",
        "2048",
        str(output_path),
    ]

    run_ffmpeg(command)


# ---------------------------------------------------------------------------
# Final concat + caption burn
# ---------------------------------------------------------------------------

def concat_and_burn_captions(segment_paths: list[Path]) -> None:
    if not segment_paths:
        raise ValueError("No video segments to concatenate.")

    if not CAPTIONS_PATH.exists():
        raise FileNotFoundError(f"Captions not found: {CAPTIONS_PATH}")

    CONCAT_LIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"file '{path.resolve().as_posix()}'"
        for path in segment_paths
    ]
    CONCAT_LIST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    concat_command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(CONCAT_LIST_PATH),
        "-c",
        "copy",
        "-fflags",
        "+genpts",
        "-max_muxing_queue_size",
        "2048",
        str(CONCAT_VIDEO_PATH),
    ]
    run_ffmpeg(concat_command)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    captions_arg = CAPTIONS_PATH.resolve().as_posix()

    final_command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(CONCAT_VIDEO_PATH),
        "-vf",
        f"ass={captions_arg}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(FPS),
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        "-max_muxing_queue_size",
        "2048",
        str(FINAL_OUTPUT_PATH),
    ]
    run_ffmpeg(final_command)


def main() -> None:
    if not TIMELINE_PATH.exists():
        raise FileNotFoundError(
            f"Timeline not found: {TIMELINE_PATH}. Run Step 1 first."
        )

    required_inputs = [STUDIO_BG, ROHAN_AVATAR, TARUN_AVATAR]
    missing = [str(path) for path in required_inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing input asset(s):\n- " + "\n- ".join(missing)
        )

    timeline = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
    segments = timeline.get("segments", [])

    if not segments:
        raise ValueError("Timeline contains no segments.")

    SEGMENT_DIR.mkdir(parents=True, exist_ok=True)

    overlays = create_overlays()

    # Build the reusable 0.5-second neutral pause segment.
    pause_duration = float(timeline.get("pause_duration", 0.5))
    build_pause_segment(
        output_path=PAUSE_VIDEO_PATH,
        overlay_path=overlays["pause"],
        duration=pause_duration,
    )

    segment_paths: list[Path] = []

    for segment in segments:
        segment_type = segment.get("type")

        if segment_type == "pause":
            segment_paths.append(PAUSE_VIDEO_PATH)
            continue

        if segment_type != "speech":
            continue

        index = int(segment["index"])
        speaker = segment["speaker"]
        output_path = (
            SEGMENT_DIR
            / f"seg_{index:03d}_{speaker.lower()}.mp4"
        )

        print(
            f"[segment] index={index} speaker={speaker} "
            f"duration={segment['duration']:.3f}s"
        )

        build_speech_segment(
            segment=segment,
            overlay_path=overlays[speaker],
            output_path=output_path,
        )
        segment_paths.append(output_path)

    concat_and_burn_captions(segment_paths)

    if not FINAL_OUTPUT_PATH.exists() or FINAL_OUTPUT_PATH.stat().st_size == 0:
        raise RuntimeError("Final podcast output was not created.")

    print(f"[done] Wrote {FINAL_OUTPUT_PATH}")
    print(
        f"[done] Final size: "
        f"{FINAL_OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        raise
