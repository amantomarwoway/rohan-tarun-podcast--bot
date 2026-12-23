#!/usr/bin/env python3
"""
Step 2: Run active-speaker Wav2Lip inference for every speech segment.

Only the active speaker's avatar is animated. The other speaker remains a
static listening avatar in Step 3.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMELINE_PATH = ROOT / "temp" / "timeline.json"
LIPSYNC_DIR = ROOT / "temp" / "lipsync"

WAV2LIP_DIR = Path(
    os.environ.get("WAV2LIP_DIR", str(ROOT / "Wav2Lip"))
).resolve()


def run_command(command: list[str], cwd: Path | None = None) -> None:
    print("[cmd]", " ".join(str(part) for part in command))
    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Command failed.\n"
            f"COMMAND: {' '.join(str(part) for part in command)}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )


def validate_wav2lip_installation() -> None:
    required = [
        WAV2LIP_DIR / "inference.py",
        WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth",
        WAV2LIP_DIR / "face_detection" / "detection" / "sfd" / "s3fd.pth",
    ]

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Wav2Lip installation is incomplete. Missing:\n- "
            + "\n- ".join(missing)
        )


def generate_lipsync(face_path: Path, audio_path: Path, output_path: Path) -> None:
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
        "2",
    ]

    run_command(command, cwd=WAV2LIP_DIR)


def main() -> None:
    if not TIMELINE_PATH.exists():
        raise FileNotFoundError(
            f"Timeline not found: {TIMELINE_PATH}. Run Step 1 first."
        )

    validate_wav2lip_installation()

    timeline = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
    segments = timeline.get("segments", [])

    if not segments:
        raise ValueError("Timeline contains no segments.")

    LIPSYNC_DIR.mkdir(parents=True, exist_ok=True)

    speech_segments = [
        segment for segment in segments if segment.get("type") == "speech"
    ]

    if not speech_segments:
        raise ValueError("Timeline contains no speech segments.")

    for segment in speech_segments:
        index = int(segment["index"])
        speaker = segment["speaker"]

        face_path = ROOT / segment["avatar"]
        audio_path = ROOT / segment["audio_wav"]
        output_path = (
            LIPSYNC_DIR
            / f"lip_{index:03d}_{speaker.lower()}.mp4"
        )

        if not face_path.exists():
            raise FileNotFoundError(f"Avatar not found: {face_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        if output_path.exists() and output_path.stat().st_size > 0:
            print(f"[skip] Existing lip-sync clip: {output_path}")
            continue

        print(
            f"[lipsync] segment={index} speaker={speaker} "
            f"duration={segment['duration']:.3f}s"
        )

        generate_lipsync(face_path, audio_path, output_path)

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(
                f"Wav2Lip did not produce a valid output: {output_path}"
            )

    print(f"[done] Generated {len(speech_segments)} lip-sync clip(s).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        raise
