#!/usr/bin/env python3
"""
Step 0: Remove backgrounds from avatar PNGs using rembg (u2net model).

Input  (originals, untouched):
    input/rohan_avatar.png
    input/tarun_avatar.png

Output (transparent PNGs, same dimensions):
    temp/processed_avatars/rohan_avatar.png
    temp/processed_avatars/tarun_avatar.png

These processed avatars are used by Step 3 for clean compositing over
studio_bg.jpg. Step 2 (Wav2Lip) still uses the ORIGINAL avatars so face
detection stays exactly as before.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from rembg import new_session, remove

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input"
PROCESSED_DIR = ROOT / "temp" / "processed_avatars"

ROHAN_INPUT = INPUT_DIR / "rohan_avatar.png"
TARUN_INPUT = INPUT_DIR / "tarun_avatar.png"

ROHAN_OUTPUT = PROCESSED_DIR / "rohan_avatar.png"
TARUN_OUTPUT = PROCESSED_DIR / "tarun_avatar.png"


def process_avatar(input_path: Path, output_path: Path, session) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Avatar not found: {input_path}")

    print(f"[rembg] Processing {input_path.name}...", flush=True)
    img = Image.open(input_path).convert("RGB")

    # remove() preserves original image dimensions.
    result = remove(img, session=session)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path, format="PNG")
    print(f"[rembg] Saved transparent avatar -> {output_path}", flush=True)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("[rembg] Loading u2net session...", flush=True)
    session = new_session("u2net")

    process_avatar(ROHAN_INPUT, ROHAN_OUTPUT, session)
    process_avatar(TARUN_INPUT, TARUN_OUTPUT, session)

    print("[rembg] Done.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        raise
