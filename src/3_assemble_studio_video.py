#!/usr/bin/env python3
"""
Step 3: Composite transparent-PNG characters onto studio_bg.jpg,
dim the inactive speaker, concat all segments, burn .ass captions,
and validate the final MP4.

FFmpeg crash fix (CVE-2026-66036 hardened builds):
- Dynamic per-frame scaling (scale=...:eval=frame) is DISABLED: modern FFmpeg
  rejects frames whose size changes between filters without a graph
  reinitialization ("Invalid argument").
- Every stage keeps a CONSTANT frame size.
- The alpha mask chain is explicitly fps-aligned and trimmed to the exact
  segment duration so alphamerge receives identical sizes and frame counts.

Zoom is currently constant (ZOOM_START=ZOOM_END=1.0).
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
TEMP_DIR = ROOT / "temp"

TIMELINE_PATH = TEMP_DIR / "timeline.json"
CAPTIONS_PATH = TEMP_DIR / "captions.ass"
SEGMENT_DIR = TEMP_DIR / "segments"
LIPSYNC_DIR = TEMP_DIR / "lipsync"
CONCAT_LIST_PATH = TEMP_DIR / "concat.txt"
CONCAT_VIDEO_PATH = TEMP_DIR / "concatenated.mp4"
PAUSE_VIDEO_PATH = TEMP_DIR / "pause_05s.mp4"

OUTPUT_DIR = ROOT / "output"
FINAL_OUTPUT_PATH = OUTPUT_DIR / "final_podcast.mp4"

STUDIO_BG = INPUT_DIR / "studio_bg.jpg"

PROCESSED_AVATAR_DIR = TEMP_DIR / "processed_avatars"
ROHAN_AVATAR = PROCESSED_AVATAR_DIR / "rohan_avatar.png"
TARUN_AVATAR = PROCESSED_AVATAR_DIR / "tarun_avatar.png"

FPS = 25
WIDTH = 1920
HEIGHT = 1080

CHAR_HEIGHT = 850
ROHAN_CENTER_X = 480
TARUN_CENTER_X = 1440
BOTTOM_MARGIN = 30

# Forward zoom disabled: dynamic scale breaks on hardened FFmpeg.
ZOOM_START = 1.0
ZOOM_END = 1.0
ZOOM_DURATION = 1.5

DIM_ACTIVE_INACTIVE = 0.65
DIM_PAUSE_BOTH = 0.80

SEGMENT_TIMEOUT = 600
CONCAT_TIMEOUT = 1800
FINAL_BURN_TIMEOUT = 5400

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
    cmd_preview = " ".join(str(part) for part in command)
    log(f"[ffmpeg {label}] {cmd_preview[:400]}{'...' if len(cmd_preview) > 400 else ''}")

    full_cmd = list(command)
    if stream_progress:
        full_cmd = full_cmd[:-1] + ["-progress", "pipe:1", "-nostats", full_cmd[-1]]

    proc = subprocess.Popen(
        full_cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    stderr_lines: list[str] = []

    def drain_stderr() -> None:
        try:
            for line in proc.stderr:
                stderr_lines.append(line)
        except Exception:
            pass

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()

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
        pass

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


def probe_video_size(path: Path) -> tuple[int, int]:
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=p=0:s=x",
                str(path),
            ],
            capture_output=True, text=True, timeout=30,
        )
        w, h = result.stdout.strip().split("x")
        return int(w), int(h)
    except Exception:
        return 0, 0


def avatar_box(png_path: Path) -> tuple[int, int]:
    """Constant target box (W, H) for an avatar, preserving aspect ratio."""
    w, h = Image.open(png_path).size
    H = CHAR_HEIGHT if CHAR_HEIGHT % 2 == 0 else CHAR_HEIGHT + 1
    W = round(H * w / h)
    if W % 2:
        W += 1
    return W, H


def scale_pad(w: int, h: int) -> str:
    return (
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black"
    )


# ---------------------------------------------------------------------------
# Pause segment
# ---------------------------------------------------------------------------

def build_pause_segment(output_path: Path, duration: float) -> None:
    dim = DIM_PAUSE_BOTH
    rw, rh = avatar_box(ROHAN_AVATAR)
    tw, th = avatar_box(TARUN_AVATAR)

    filter_complex = (
        "[0:v]scale=1920:1080,setsar=1[bg];"
        f"[1:v]fps={FPS},{scale_pad(rw, rh)},format=rgba,"
        f"colorchannelmixer=rr={dim}:gg={dim}:bb={dim}:aa=1[rohan];"
        f"[2:v]fps={FPS},{scale_pad(tw, th)},format=rgba,"
        f"colorchannelmixer=rr={dim}:gg={dim}:bb={dim}:aa=1[tarun];"
        f"[bg][rohan]overlay=x={ROHAN_CENTER_X}-w/2:y=H-h-{BOTTOM_MARGIN}:shortest=1[bg1];"
        f"[bg1][tarun]overlay=x={TARUN_CENTER_X}-w/2:y=H-h-{BOTTOM_MARGIN}:shortest=1[outv];"
        "[3:a]anull[outa]"
    )

    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-loop", "1", "-framerate", str(FPS), "-i", str(STUDIO_BG),
        "-loop", "1", "-framerate", str(FPS), "-i", str(ROHAN_AVATAR),
        "-loop", "1", "-framerate", str(FPS), "-i", str(TARUN_AVATAR),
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

def build_speech_segment(segment: dict[str, Any], output_path: Path) -> None:
    index = int(segment["index"])
    speaker = segment["speaker"]
    duration = float(segment["duration"])

    lip_path = LIPSYNC_DIR / f"lip_{index:03d}_{speaker.lower()}.mp4"
    audio_path = ROOT / segment["audio_mp3"]

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    if speaker == "Rohan":
        active_center_x = ROHAN_CENTER_X
        inactive_center_x = TARUN_CENTER_X
        active_avatar = ROHAN_AVATAR
        inactive_avatar = TARUN_AVATAR
        audio_eq = ROHAN_EQ
    elif speaker == "Tarun":
        active_center_x = TARUN_CENTER_X
        inactive_center_x = ROHAN_CENTER_X
        active_avatar = TARUN_AVATAR
        inactive_avatar = ROHAN_AVATAR
        audio_eq = TARUN_EQ
    else:
        raise ValueError(f"Unsupported speaker: {speaker}")

    lip_frames = probe_video_frames(lip_path)
    use_lipsync = lip_frames > 0
    if not use_lipsync:
        log(f"[warn] Lip-sync clip invalid or missing for segment {index} "
            f"(frames={lip_frames}); using static avatar fallback.")

    aw, ah = avatar_box(active_avatar)
    iw, ih = avatar_box(inactive_avatar)

    if use_lipsync:
        lw, lh = probe_video_size(lip_path)
        if lw and lh:
            a1 = lw / lh
            a2 = aw / ah
            if abs(a1 - a2) / a2 > 0.02:
                log(f"[warn] segment {index}: lip-sync aspect {lw}x{lh} differs "
                    f"from avatar {aw}x{ah}; alpha mask alignment may be imperfect.")

    inactive_filter = (
        f"fps={FPS},{scale_pad(iw, ih)},format=rgba,"
        f"colorchannelmixer=rr={DIM_ACTIVE_INACTIVE}:"
        f"gg={DIM_ACTIVE_INACTIVE}:bb={DIM_ACTIVE_INACTIVE}:aa=1"
    )

    if use_lipsync:
        filter_complex = (
            "[0:v]scale=1920:1080,setsar=1[bg];"
            f"[1:v]setpts=PTS-STARTPTS,fps={FPS},{scale_pad(aw, ah)},"
            "format=rgba,"
            "tpad=stop_mode=clone:stop_duration=5,"
            f"trim=duration={duration:.6f},"
            "setpts=PTS-STARTPTS[lip];"
            "[2:v]format=rgba,alphaextract[a_raw];"
            f"[a_raw]fps={FPS},{scale_pad(aw, ah)},format=gray,"
            f"trim=duration={duration:.6f},"
            "setpts=PTS-STARTPTS[alpha];"
            "[lip][alpha]alphamerge,format=rgba[active];"
            f"[3:v]{inactive_filter}[inactive];"
            f"[bg][inactive]overlay=x={inactive_center_x}-w/2:y=H-h-{BOTTOM_MARGIN}:shortest=1[bg1];"
            f"[bg1][active]overlay=x={active_center_x}-w/2:y=H-h-{BOTTOM_MARGIN}:shortest=1[outv];"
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
            "-i", str(lip_path),
            "-loop", "1", "-framerate", str(FPS), "-i", str(active_avatar),
            "-loop", "1", "-framerate", str(FPS), "-i", str(inactive_avatar),
            "-i", str(audio_path),
            "-filter_complex", filter_complex,
            "-map", "[outv]", "-map", "[outa]",
            "-t", f"{duration:.6f}",
            "-r", str(FPS),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-max_muxing_queue_size", "2048",
            str(output_path),
        ]
    else:
        filter_complex = (
            "[0:v]scale=1920:1080,setsar=1[bg];"
            f"[1:v]fps={FPS},{scale_pad(aw, ah)},format=rgba,"
            f"tpad=stop_mode=clone:stop_duration={duration + 2:.3f},"
            f"trim=duration={duration:.6f},"
            "setpts=PTS-STARTPTS[active];"
            f"[2:v]{inactive_filter}[inactive];"
            f"[bg][inactive]overlay=x={inactive_center_x}-w/2:y=H-h-{BOTTOM_MARGIN}:shortest=1[bg1];"
            f"[bg1][active]overlay=x={active_center_x}-w/2:y=H-h-{BOTTOM_MARGIN}:shortest=1[outv];"
            "[3:a]aresample=44100:async=1:first_pts=0,"
            "aformat=channel_layouts=stereo,"
            f"{audio_eq},"
            "apad=pad_dur=1,"
            f"atrim=duration={duration:.6f},"
            "asetpts=PTS-STARTPTS[outa]"
        )

        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", str(FPS), "-i", str(STUDIO_BG),
            "-loop", "1", "-framerate", str(FPS), "-i", str(active_avatar),
            "-loop", "1", "-framerate", str(FPS), "-i", str(inactive_avatar),
            "-i", str(audio_path),
            "-filter_complex", filter_complex,
            "-map", "[outv]", "-map", "[outa]",
            "-t", f"{duration:.6f}",
            "-r", str(FPS),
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

    freed = 0
    for path in segment_paths:
        if path == PAUSE_VIDEO_PATH:
            continue
        try:
            if path.exists():
                freed += path.stat().st_size
                path.unlink()
        except Exception:
            pass
    log(f"[cleanup] Freed {freed / 1024 / 1024:.1f} MB from intermediate segments")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    captions_arg = CAPTIONS_PATH.resolve().as_posix()

    log("[final] Burning captions (veryfast, crf 20)...")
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
        raise FileNotFoundError(
            "Missing input asset(s):\n- " + "\n- ".join(missing) +
            "\n\nHint: 'temp/processed_avatars/*' are created by Step 0 "
            "(0_remove_background.py). Make sure Step 0 ran before Step 3."
        )

    timeline = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
    segments = timeline.get("segments", [])
    if not segments:
        raise ValueError("Timeline contains no segments.")

    expected_total = float(timeline.get("total_duration", 0.0))
    log(f"[start] timeline segments={len(segments)} total_duration={expected_total:.2f}s")

    SEGMENT_DIR.mkdir(parents=True, exist_ok=True)

    pause_duration = float(timeline.get("pause_duration", 0.5))
    build_pause_segment(PAUSE_VIDEO_PATH, pause_duration)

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

        build_speech_segment(segment, output_path)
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
