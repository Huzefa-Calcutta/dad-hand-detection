#!/usr/bin/env python3
"""
Extract the DAD dataset from its 10-part RAR archive.

Usage:
    python scripts/extract.py \
        --rar_dir  /path/to/downloaded_parts \
        --out_dir  /path/to/DAD_extracted
"""

import argparse
import os
import subprocess
from pathlib import Path


def check_unrar():
    try:
        subprocess.run(["unrar"], capture_output=True)
        return True
    except FileNotFoundError:
        print("unrar not found. Install it first:")
        print("  Ubuntu/Debian : sudo apt-get install unrar")
        print("  macOS         : brew install rar")
        return False


def extract(rar_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    part1 = rar_dir / "DAD.part01.rar"
    if not part1.exists():
        candidates = sorted(rar_dir.glob("*.part01.rar"))
        if not candidates:
            raise FileNotFoundError(f"Cannot find DAD.part01.rar in {rar_dir}")
        part1 = candidates[0]

    missing = [rar_dir / f"DAD.part{i:02d}.rar"
               for i in range(1, 11)
               if not (rar_dir / f"DAD.part{i:02d}.rar").exists()]
    if missing:
        print(f"Warning: missing parts: {[m.name for m in missing]}")

    print(f"Extracting {part1.name} -> {out_dir} (~95 GB, this takes a while)...")
    result = subprocess.run(
        ["unrar", "x", "-y", str(part1), str(out_dir) + os.sep]
    )
    if result.returncode != 0:
        raise RuntimeError(f"Extraction failed (code {result.returncode})")

    print("Done.")
    subjects = [d.name for d in sorted(out_dir.iterdir()) if d.is_dir()]
    print(f"Found {len(subjects)} subject folders: {subjects[:3]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rar_dir",  required=True)
    parser.add_argument("--out_dir",  required=True)
    args = parser.parse_args()

    if not check_unrar():
        exit(1)

    extract(Path(args.rar_dir), Path(args.out_dir))
