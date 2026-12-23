#!/usr/bin/env python3
"""
Step 3: Create studio card overlays with Pillow, composite active and inactive
speakers over studio_bg.jpg, apply dynamic zoom, dimming, persona-specific
audio mastering, concat all segments, and burn Hinglish .ass captions.

Optimized + robust:
- Live FFmpeg progress via `-progress pipe:1` (visible during final encode).
- Per-command timeout so no hang can waste hours.
- Lip-sync clip pre-validation; corrupt/0-frame clip -> static avatar fallback.
- `shortest=1` on every overlay to prevent framesync deadlock.
- Intermediate segments encoded with `ultrafast`; final burn with `veryfast`.
- Intermediate segment files auto-deleted after concat to free disk.
- Final MP4 validated via ffprobe (duration + streams).
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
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

# Per-command timeouts (seconds).
SEGMENT_TIMEOUT = 600       # 10 min for one speech/pause segment
CONCAT_TIMEOUT = 1800       # 30 min for stream-copy concat
FINAL_BURN_TIMEOUT = 5400   # 90 min for final caption burn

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

def log(*args: Any) -> None:
    print(*args, flush=True)


def run_ffmpeg(
    command: list[str],
    cwd: Path | None = None,
    timeout: int = SEGMENT_TIMEOUT,
    label: str = "ffmpeg",
    stream_progress: bool = False,
) -> None:
    """
    Run FFmpeg with a hard timeout.

    When stream_progress=True, uses `-progress pipe:1` and prints a condensed
    progress line every ~30s (useful for the long final caption burn).
    """
    cmd_preview = " ".join(str(part) for part in command)
    log(f"[ffmpeg {label}] {cmd_preview[:400]}{'...' if len(cmd_preview) > 400 else ''}")

    full_cmd = list(command)
    if stream_progress:
        # Insert -progress pipe:1 -nostats before the final output arg.
        full_cmd = full_cmd[:-1] + ["-progress", "pipe:1", "-nostats", full_cmd[-1]]

    proc = subprocess.Popen(
        full_cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    # Drain stderr in background thread so stdout reader never blocks.
    stderr_lines: list[str] = []

    def drain_stderr() -> None:
        try:
            for line in proc.stderr:
                stderr_lines.append(line)
        except Exception:
            pass

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()

    # Watchdog: kill process if it exceeds timeout.
    timed_out = [False]

    def watchdog() -> None:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out[0] = True
            try:
                proc.kill()
            except Exception:
                pass

    watchdog_thread = threading.Thread(target=watchdog, daemon=True)
    watchdog_thread.start()

    # Read stdout (only meaningful with -progress pipe:1).
    progress_block: dict[str, str] = {}
    last_print = time.time()

    try:
        for line in proc.stdout:
            line = line.strip()
            if "=" in line:
                k, _, v = line.partition("=")
                progress_block[k] = v
            if line in ("progress=continue", "progress=end"):
                if stream_progress and (line == "progress=end" or time.time() - last_print > 30):
                    log(
                        f"  [{label}] frame={progress_block.get('frame', '?')} "
                        f"time={progress_block.get('out_time', '?')} "
                        f"speed={progress_block.get('speed', '?')}"
                    )
                    last_print = time.time()
                progress_block = {}
    except Exception:
        pass  # Process was killed; stdout closed abruptly.

    proc.wait()
    watchdog_thread.join(timeout=2)
    stderr_thread.join(timeout=5)

    if timed_out[0]:
        raise RuntimeError(
            f"FFmpeg timed out after {timeout}s ({label})\n"
            f"COMMAND: {cmd_preview}\n"
            f"STDERR (last 40 lines):\n{''.join(stderr_lines[-40:])}"
        )

    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed ({label}) rc={proc.returncode}\n"
            f"COMMAND: {cmd_preview}\n"
            f"STDERR:\n{''.join(stderr_lines)}"
        )


def probe_video_frames(path: Path) -> int:
    """Return video packet count; 0 if file is missing or unusable."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-count_packets",
                "-show_entries", "stream=nb_read_packets",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0:
            return 0
        out = result.stdout.strip().splitlines()
        if not out:
            return 0
        return int(out[0].strip())
    except Exception:
        return 0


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

def draw_card_border(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], rgb: tuple[int, int, int], active: bool) -> None:
    if active:
        for width, alpha in ((28, 35), (20, 65), (12, 120), (6, 255)):
            draw.rounded_rectangle(box, radius=36, outline=rgb + (alpha,), width=width)
    else:
        draw.rounded_rectangle(box, radius=36, outline=rgb + (180,), width=7)


def draw_nameplate(draw: ImageDraw.ImageDraw, center_x: int, top_y: int, text: str, accent: tuple[int, int, int], active: bool) -> None:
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

    draw_card_border(draw, ROHAN_CARD_BOX, CYAN if rohan_active else MUTED, rohan_active)
    draw_card_border(draw, TARUN_CARD_BOX, GOLD if tarun_active else MUTED, tarun_active)

    draw_nameplate(draw, 480, 836, "ROHAN  •  Questioner", CYAN, rohan_active)
    draw_nameplate(draw, 1440, 836, "TARUN  •  Mentor", GOLD, tarun_active)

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

def build_pause_segment(output_path: Path, overlay_path: Path, duration: float) -> None:
    filter_complex = (
        "[0:v]scale=1920:1080,setsar=1[bg];"
        "[1:v]scale=600:600:force_original_aspect_ratio=increase,"
        "crop=600:600,eq=brightness=-0.08[rohan];"
        "[2:v]scale=600:600:force_original_aspect_ratio=increase,"
        "crop=600:600,eq=brightness=-0.08[tarun];"
        "[bg][rohan]overlay=x=180:y=220:shortest=1[bg1];"
        "[bg1][tarun]overlay=x=1140:y=220:shortest=1[bg2];"
        "[bg2][3:v]overlay=0:0:shortest=1[outv];"
        "[4:a]anull[outa]"
    )

    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-loop", "1", "-framerate", str(FPS), "-i", str(STUDIO_BG),
        "-loop", "1", "-framerate", str(FPS), "-i", str(ROHAN_AVATAR),
        "-loop", "1", "-framerate", str(FPS), "-i", str(TARUN_AVATAR),
        "-loop", "1", "-framerate", str(FPS), "-i", str(overlay_path),
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
        "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", "[outa]",
        "-t", f"{duration:.6f}",
        "-r", str(FPS),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-max_muxing_queue_size", "2048",
        str(output_path),
    ]
    run_ffmpeg(command, timeout=120, label="pause")


# ---------------------------------------------------------------------------
# Speech segment
# ---------------------------------------------------------------------------

def build_speech_segment(segment: dict[str, Any], overlay_path: Path, output_path: Path) -> None:
    index = int(segment["index"])
    speaker = segment["speaker"]
    duration = float(segment["duration"])

    lip_path = LIPSYNC_DIR / f"lip_{index:03d}_{speaker.lower()}.mp4"
    audio_path = ROOT / segment["audio_mp3"]

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    if speaker == "Rohan":
        active_x = ROHAN_CARD_X
        inactive_x = TARUN_CARD_X
        active_avatar = ROHAN_AVATAR
        inactive_avatar = TARUN_AVATAR
        audio_eq = ROHAN_EQ
    elif speaker == "Tarun":
        active_x = TARUN_CARD_X
        inactive_x = ROHAN_CARD_X
        active_avatar = TARUN_AVATAR
        inactive_avatar = ROHAN_AVATAR
        audio_eq = TARUN_EQ
    else:
        raise ValueError(f"Unsupported speaker: {speaker}")

    # Validate lip-sync clip. If corrupt / empty, fall back to a static zoomed avatar.
    lip_frames = probe_video_frames(lip_path)
    use_lipsync = lip_frames > 0
    if not use_lipsync:
        log(f"[warn] Lip-sync clip invalid or missing for segment {index} "
            f"(frames={lip_frames}); using static avatar fallback.")

    if use_lipsync:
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
        active_input_args = ["-i", str(lip_path)]
    else:
        # Static avatar fallback (no eval=frame, no moving scale) - 100% safe.
        active_filter = (
            "scale=600:600:force_original_aspect_ratio=increase,"
            "crop=600:600,"
            f"tpad=stop_mode=clone:stop_duration={duration + 2:.3f},"
            f"trim=duration={duration:.6f},"
            "setpts=PTS-STARTPTS"
        )
        active_input_args = ["-loop", "1", "-framerate", str(FPS), "-i", str(active_avatar)]

    inactive_filter = (
        "scale=600:600:force_original_aspect_ratio=increase,"
        "crop=600:600,"
        "eq=brightness=-0.16"
    )

    filter_complex = (
        "[0:v]scale=1920:1080,setsar=1[bg];"
        f"[1:v]{active_filter}[active];"
        f"[2:v]{inactive_filter}[inactive];"
        f"[bg][inactive]overlay=x={inactive_x}:y={CARD_Y}:shortest=1[bg1];"
        f"[bg1][active]overlay=x={active_x}:y={CARD_Y}:shortest=1[bg2];"
        "[bg2][3:v]overlay=0:0:shortest=1[outv];"
        "[4:a]aresample=44100:async=1:first_pts=0,"
        "aformat=channel_layouts=stereo,"
        f"{audio_eq},"
        "apad=pad_dur=1,"
        f"atrim=duration={duration:.6f},"
        "asetpts=PTS-STARTPTS[outa]"
    )

    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-loop", "1", "-framerate", str(FPS), "-i", str(STUDIO_BG),
        *active_input_args,
        "-loop", "1", "-framerate", str(FPS), "-i", str(inactive_avatar),
        "-loop", "1", "-framerate", str(FPS), "-i", str(overlay_path),
        "-i", str(audio_path),
        "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", "[outa]",
        "-t", f"{duration:.6f}",
        "-r", str(FPS),
        # Intermediate: ultrafast for speed (final re-encode fixes quality).
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-max_muxing_queue_size", "2048",
        str(output_path),
    ]
    run_ffmpeg(command, timeout=SEGMENT_TIMEOUT, label=f"seg_{index:03d}_{speaker.lower()}")


# ---------------------------------------------------------------------------
# Final concat + caption burn
# ---------------------------------------------------------------------------

def concat_and_burn_captions(segment_paths: list[Path]) -> None:
    if not segment_paths:
        raise ValueError("No video segments to concatenate.")
    if not CAPTIONS_PATH.exists():
        raise FileNotFoundError(f"Captions not found: {CAPTIONS_PATH}")

    CONCAT_LIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"file '{path.resolve().as_posix()}'" for path in segment_paths]
    CONCAT_LIST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    log(f"[concat] {len(segment_paths)} segments -> {CONCAT_VIDEO_PATH.name}")
    concat_command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(CONCAT_LIST_PATH),
        "-c", "copy", "-fflags", "+genpts",
        "-max_muxing_queue_size", "2048",
        str(CONCAT_VIDEO_PATH),
    ]
    run_ffmpeg(concat_command, timeout=CONCAT_TIMEOUT, label="concat")

    # Concat succeeded - delete intermediate segment files to free disk space
    # before the final caption burn (which writes a large output file).
    freed = 0
    for path in segment_paths:
        if path == PAUSE_VIDEO_PATH:
            continue  # pause is reused; keep it
        try:
            if path.exists():
                freed += path.stat().st_size
                path.unlink()
        except Exception:
            pass
    log(f"[cleanup] Freed {freed / 1024 / 1024:.1f} MB from intermediate segments")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    captions_arg = CAPTIONS_PATH.resolve().as_posix()

    # Final: veryfast preset (faster than medium, quality still clean at crf 20).
    log("[final] Burning Hinglish captions (veryfast, crf 20)...")
    final_command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(CONCAT_VIDEO_PATH),
        "-vf", f"ass={captions_arg}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-r", str(FPS),
        "-c:a", "copy",
        "-movflags", "+faststart",
        "-max_muxing_queue_size", "2048",
        str(FINAL_OUTPUT_PATH),
    ]
    run_ffmpeg(
        final_command,
        timeout=FINAL_BURN_TIMEOUT,
        label="final_burn",
        stream_progress=True,
    )


def validate_final_output(expected_duration: float) -> None:
    """Verify final MP4 integrity, duration, and required streams."""
    if not FINAL_OUTPUT_PATH.exists() or FINAL_OUTPUT_PATH.stat().st_size == 0:
        raise RuntimeError("Final podcast output was not created or is empty.")

    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "format=duration,size:stream=codec_name,codec_type,width,height,r_frame_rate",
            "-of", "json", str(FINAL_OUTPUT_PATH),
        ],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Final MP4 ffprobe failed: {result.stderr}")

    data = json.loads(result.stdout)
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    duration = float(fmt.get("duration", 0))
    size = int(fmt.get("size", 0))

    log(f"[validate] duration={duration:.2f}s  size={size / 1024 / 1024:.2f} MB")

    if duration < expected_duration - 5:
        raise RuntimeError(
            f"Final duration too short: {duration:.2f}s vs expected ~{expected_duration:.2f}s"
        )
    if size == 0:
        raise RuntimeError("Final MP4 is empty")

    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    if not has_video:
        raise RuntimeError("Final MP4 missing video stream")
    if not has_audio:
        raise RuntimeError("Final MP4 missing audio stream")

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream:
        log(f"[validate] video: {video_stream.get('codec_name')} "
            f"{video_stream.get('width')}x{video_stream.get('height')} "
            f"@{video_stream.get('r_frame_rate')}")

    log("[validate] ✅ Final MP4 passed all checks")


def main() -> None:
    if not TIMELINE_PATH.exists():
        raise FileNotFoundError(f"Timeline not found: {TIMELINE_PATH}. Run Step 1 first.")

    required_inputs = [STUDIO_BG, ROHAN_AVATAR, TARUN_AVATAR]
    missing = [str(path) for path in required_inputs if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing input asset(s):\n- " + "\n- ".join(missing))

    timeline = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
    segments = timeline.get("segments", [])
    if not segments:
        raise ValueError("Timeline contains no segments.")

    expected_total = float(timeline.get("total_duration", 0.0))
    log(f"[start] timeline segments={len(segments)} total_duration={expected_total:.2f}s")

    SEGMENT_DIR.mkdir(parents=True, exist_ok=True)
    overlays = create_overlays()

    pause_duration = float(timeline.get("pause_duration", 0.5))
    build_pause_segment(PAUSE_VIDEO_PATH, overlays["pause"], pause_duration)

    segment_paths: list[Path] = []
    speech_count = 0
    total_speech = sum(1 for s in segments if s.get("type") == "speech")
    log(f"[start] building {total_speech} speech segments...")

    for segment in segments:
        segment_type = segment.get("type")
        if segment_type == "pause":
            segment_paths.append(PAUSE_VIDEO_PATH)
            continue
        if segment_type != "speech":
            continue

        index = int(segment["index"])
        speaker = segment["speaker"]
        output_path = SEGMENT_DIR / f"seg_{index:03d}_{speaker.lower()}.mp4"

        speech_count += 1
        log(f"[segment {speech_count}/{total_speech}] "
            f"index={index} speaker={speaker} duration={segment['duration']:.3f}s")

        build_speech_segment(segment, overlays[speaker], output_path)
        segment_paths.append(output_path)

    concat_and_burn_captions(segment_paths)
    validate_final_output(expected_total)

    log(f"[done] Wrote {FINAL_OUTPUT_PATH}")
    log(f"[done] Final size: {FINAL_OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        raise
