#!/usr/bin/env python3
"""Generate fresh Wav2Lip clips from both characters in studio_bg.jpg."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

STUDIO_BG = ROOT / "input" / "studio_bg.jpg"
TIMELINE = ROOT / "temp" / "timeline.json"
FACE_DIR = ROOT / "temp" / "faces"
LIPSYNC_DIR = ROOT / "temp" / "lipsync"

WAV2LIP_DIR = Path(
    os.environ.get("WAV2LIP_DIR", str(ROOT / "Wav2Lip"))
).resolve()

# Reference resolution for the original face coordinates.
REFERENCE_WIDTH = 2048
REFERENCE_HEIGHT = 1156

# Face regions at reference resolution.
# Format: (left, top, right, bottom).
FACE_REGIONS = {
    0: (370, 335, 720, 680),       # First speaker: left character
    1: (1410, 335, 1770, 680),    # Second speaker: right character
}


def run_command(
    command: list[str],
    cwd: Path | None = None,
) -> None:
    print("[cmd]", " ".join(map(str, command)), flush=True)

    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}):\n"
            f"{' '.join(map(str, command))}\n"
            f"STDOUT:\n{result.stdout[-4000:]}\n"
            f"STDERR:\n{result.stderr[-6000:]}"
        )


def validate_installation() -> None:
    required = [
        WAV2LIP_DIR / "inference.py",
        WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth",
        WAV2LIP_DIR
        / "face_detection"
        / "detection"
        / "sfd"
        / "s3fd.pth",
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Wav2Lip installation is incomplete:\n- "
            + "\n- ".join(missing)
        )


def scale_face_region(
    region: tuple[int, int, int, int],
    scale_x: float,
    scale_y: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:

    x1, y1, x2, y2 = region

    scaled = (
        round(x1 * scale_x),
        round(y1 * scale_y),
        round(x2 * scale_x),
        round(y2 * scale_y),
    )

    sx1, sy1, sx2, sy2 = scaled

    if not (
        0 <= sx1 < sx2 <= width
        and 0 <= sy1 < sy2 <= height
    ):
        raise ValueError(
            f"Invalid scaled face region: {scaled}. "
            f"Image dimensions: {width}x{height}"
        )

    return scaled


def prepare_face_crops() -> dict[int, Path]:
    if not STUDIO_BG.is_file():
        raise FileNotFoundError(
            f"Studio image not found: {STUDIO_BG}"
        )

    with Image.open(STUDIO_BG) as source:
        image = source.convert("RGB")

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Invalid studio image dimensions: {width}x{height}"
        )

    # Automatically adapt coordinates to the actual image size.
    scale_x = width / REFERENCE_WIDTH
    scale_y = height / REFERENCE_HEIGHT

    print(
        f"[image] Actual dimensions: {width}x{height}",
        flush=True,
    )

    print(
        f"[image] Coordinate scaling: "
        f"x={scale_x:.6f}, y={scale_y:.6f}",
        flush=True,
    )

    FACE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    crops: dict[int, Path] = {}

    for slot, original_region in FACE_REGIONS.items():

        scaled_region = scale_face_region(
            original_region,
            scale_x,
            scale_y,
            width,
            height,
        )

        crop_path = FACE_DIR / f"speaker_{slot}.png"

        face_crop = image.crop(scaled_region)

        face_crop.save(
            crop_path,
            format="PNG",
        )

        if not crop_path.is_file() or crop_path.stat().st_size == 0:
            raise RuntimeError(
                f"Failed to create face crop for speaker {slot}"
            )

        crops[slot] = crop_path

        print(
            f"[face] speaker_slot={slot} "
            f"original_region={original_region} "
            f"scaled_region={scaled_region} "
            f"crop_size={face_crop.size} "
            f"output={crop_path}",
            flush=True,
        )

    image.close()

    if len(crops) != 2:
        raise RuntimeError(
            f"Expected 2 face crops, generated {len(crops)}."
        )

    return crops


def generate_lipsync(
    face_path: Path,
    audio_path: Path,
    output_path: Path,
) -> None:

    if not face_path.is_file():
        raise FileNotFoundError(
            f"Face crop missing: {face_path}"
        )

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file missing: {audio_path}"
        )

    command = [
        sys.executable,
        "inference.py",
        "--checkpoint_path",
        "checkpoints/wav2lip_gan.pth",
        "--face",
        str(face_path.resolve()),
        "--audio",
        str(audio_path.resolve()),
        "--outfile",
        str(output_path.resolve()),
        "--nosmooth",
        "--resize_factor",
        "1",
    ]

    run_command(
        command,
        cwd=WAV2LIP_DIR,
    )

    if (
        not output_path.is_file()
        or output_path.stat().st_size == 0
    ):
        raise RuntimeError(
            f"Wav2Lip did not create a valid clip: {output_path}"
        )


def main() -> None:

    if not TIMELINE.is_file():
        raise FileNotFoundError(
            f"Timeline missing: {TIMELINE}. Run Step 1 first."
        )

    validate_installation()

    # Remove previous outputs to ensure fresh generation.
    if LIPSYNC_DIR.exists():
        shutil.rmtree(LIPSYNC_DIR)

    if FACE_DIR.exists():
        shutil.rmtree(FACE_DIR)

    LIPSYNC_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FACE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    crops = prepare_face_crops()

    timeline = json.loads(
        TIMELINE.read_text(encoding="utf-8")
    )

    segments = [
        segment
        for segment in timeline.get("segments", [])
        if segment.get("type") == "speech"
    ]

    if not segments:
        raise ValueError(
            "Timeline contains no speech segments."
        )

    for position, segment in enumerate(
        segments,
        start=1,
    ):

        index = int(segment["index"])
        slot = int(segment["speaker_slot"])

        if slot not in crops:
            raise ValueError(
                f"Invalid speaker slot {slot} "
                f"in segment {index}."
            )

        audio_path = ROOT / segment["audio_wav"]

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Speech audio missing: {audio_path}"
            )

        output_path = (
            LIPSYNC_DIR
            / f"lip_{index:04d}_slot{slot}.mp4"
        )

        print(
            f"[lipsync] {position}/{len(segments)} "
            f"speaker={segment['speaker']} "
            f"slot={slot}",
            flush=True,
        )

        generate_lipsync(
            crops[slot],
            audio_path,
            output_path,
        )

        segment["lipsync_video"] = str(
            output_path.relative_to(ROOT)
        ).replace("\\", "/")

    TIMELINE.write_text(
        json.dumps(
            timeline,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        f"[done] Fresh lip-sync clips generated: "
        f"{len(segments)}",
        flush=True,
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
