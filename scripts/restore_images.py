#!/usr/bin/env python3
"""Repopulate datasets/brand_exterior_v2/ from the original project archive.

Only needed if the image folders are missing. The package normally ships with
all 3,902 images already in place.

The original archive stores the Arabic brand folders as escaped names such as
``#U062a#U0648#U064a#U0648#U062a#U0627`` instead of ``تويوتا``. This script
decodes them, so the folder tree matches the ``relative_path`` column of the
split CSVs and every script can find every image.

Usage:
    python scripts/restore_images.py --archive "/path/to/car_price (2).zip"
    python scripts/restore_images.py --archive old.zip --dry-run
    python scripts/restore_images.py --archive old.zip --dest /tmp/check
"""
import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "datasets" / "brand_exterior_v2"
SPLITS = ("train", "val", "test")
MARKER = "brand_data_exterior_v2/"


def decode(name: str) -> str:
    """Turn #U062a#U0648... back into real characters."""
    return re.sub(r"#U([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), name)


def target_for(entry: str, dest: Path):
    """Map one zip entry to its destination path, or None if it is not a dataset image."""
    name = entry.replace("\\", "/")
    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
        return None
    if MARKER not in name:
        return None
    tail = name.split(MARKER, 1)[1]
    split = tail.split("/", 1)[0]
    if split not in SPLITS:
        return None
    return dest.joinpath(*[decode(p) for p in tail.split("/")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, help="the original .zip")
    ap.add_argument("--dest", default=str(DEFAULT_DEST), help="dataset folder to fill")
    ap.add_argument("--dry-run", action="store_true", help="report what would be written, write nothing")
    args = ap.parse_args()

    archive = Path(args.archive)
    if not archive.is_file():
        sys.exit(f"archive not found: {archive}")
    dest = Path(args.dest)

    written = skipped = 0
    with zipfile.ZipFile(archive) as zf:
        for entry in zf.namelist():
            out = target_for(entry, dest)
            if out is None:
                continue
            if out.is_file():
                skipped += 1
                continue
            if not args.dry_run:
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(entry) as src, open(out, "wb") as dst:
                    dst.write(src.read())
            written += 1

    verb = "would write" if args.dry_run else "wrote"
    print(f"{verb} {written} images, skipped {skipped} already present")
    print(f"destination: {dest}")

    counts = {}
    for split in SPLITS:
        counts[split] = sum(1 for _ in (dest / split).rglob("*.jpg")) if (dest / split).is_dir() else 0
    print("on disk now:", ", ".join(f"{k}={v}" for k, v in counts.items()), f"(expected train=3076 val=416 test=410)")
    if not args.dry_run and counts != {"train": 3076, "val": 416, "test": 410}:
        sys.exit("count mismatch — check the archive is the right one")


if __name__ == "__main__":
    main()
