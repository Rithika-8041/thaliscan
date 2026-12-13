"""ThaliScan - Step 1: list what is inside the downloaded Khana dataset.

READ-ONLY: never moves, edits or deletes dataset files. Khana's image files have
no extension (no .jpg), so each file's type is read from its first few bytes.
It does not fully decode images (we deep-check only the dishes we pick later).

Run from the ThaliScan project folder:
    .venv/bin/python explore_khana.py data/khana

(Use the folder you unzipped into; the script searches inside it.)

It prints and saves (reports/khana_class_counts.csv):
  - the folder layout it found (with or without train/val/test folders)
  - every dish with its image count per split, largest first
  - any label/taxonomy files shipped in the download
"""
from collections import defaultdict
from pathlib import Path
import csv
import sys

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test", "testing": "test"}
ROOT = Path(__file__).resolve().parent


def sniff_format(p):
    """Image type from the file's first bytes (Khana files have no extension)."""
    try:
        with p.open("rb") as f:
            head = f.read(12)
    except OSError:
        return None
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:2] == b"BM":
        return "bmp"
    return None


FORMAT_COUNTS = defaultdict(int)


def is_image(p):
    if not p.is_file() or p.name.startswith(".") or p.name.startswith("._"):
        return False
    if p.suffix.lower() in IMAGE_EXTENSIONS:
        FORMAT_COUNTS[p.suffix.lower().lstrip(".")] += 1
        return True
    fmt = sniff_format(p)
    if fmt:
        FORMAT_COUNTS[fmt + " (no extension)"] += 1
        return True
    FORMAT_COUNTS["not an image"] += 1
    return False


def image_dirs(base):
    """Every folder that directly contains images, with its image count."""
    counts = defaultdict(int)
    for p in base.rglob("*"):
        if "__MACOSX" in p.parts:
            continue
        if is_image(p):
            counts[p.parent] += 1
    return counts


def main():
    if len(sys.argv) != 2:
        print("Usage: .venv/bin/python explore_khana.py <folder you unzipped Khana into>")
        sys.exit(1)
    base = Path(sys.argv[1]).expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Folder not found: {base}")

    zips = [p for p in base.rglob("*.zip") if "__MACOSX" not in p.parts]
    if zips:
        print("Note: there are still zip files inside the folder (unzip them first if no images are found):")
        for z in zips[:5]:
            print(f"  {z.relative_to(base)}")

    print("Scanning folders (reading the first bytes of each file; about a minute) ...")
    dirs = image_dirs(base)
    if not dirs:
        raise FileNotFoundError("No images found. Check that the download is fully unzipped.")

    # Each image folder is treated as one dish. If its parent is a split folder
    # (train/val/test), record the split too.
    table = defaultdict(lambda: defaultdict(int))
    layouts = set()
    for folder, n in dirs.items():
        dish = folder.name
        split = SPLIT_ALIASES.get(folder.parent.name.lower(), "all")
        layouts.add("with train/val/test folders" if split != "all" else "one folder per dish (no split folders)")
        table[dish][split] += n

    total = sum(dirs.values())
    splits = [s for s in ("train", "val", "test", "all") if any(s in v for v in table.values())]
    print("\nFile types: " + ", ".join(f"{k}={v}" for k, v in sorted(FORMAT_COUNTS.items(), key=lambda kv: -kv[1])))
    print(f"Layout found: {', '.join(sorted(layouts))}")
    print(f"Dishes (folders with images): {len(table)}   Total images: {total}\n")

    rows = sorted(table.items(), key=lambda kv: -sum(kv[1].values()))
    print(f"{'#':>3s}  {'dish':30s}" + "".join(f"{s:>8s}" for s in splits) + f"{'total':>8s}")
    for i, (dish, per_split) in enumerate(rows, 1):
        print(f"{i:3d}  {dish[:30]:30s}" + "".join(f"{per_split.get(s, 0):8d}" for s in splits)
              + f"{sum(per_split.values()):8d}")

    sizes = [sum(v.values()) for _, v in rows]
    print(f"\nImages per dish: smallest {min(sizes)}, median {sorted(sizes)[len(sizes) // 2]}, largest {max(sizes)}")

    extra = [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".csv", ".json"}
             and "__MACOSX" not in p.parts]
    if extra:
        print("\nLabel / info files in the download:")
        for p in extra[:20]:
            print(f"  {p.relative_to(base)}  ({p.stat().st_size // 1024} KB)")

    (ROOT / "reports").mkdir(exist_ok=True)
    out = ROOT / "reports" / "khana_class_counts.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dish", *splits, "total"])
        for dish, per_split in rows:
            writer.writerow([dish, *[per_split.get(s, 0) for s in splits], sum(per_split.values())])
    print(f"\nSaved: {out}")
    print("No dataset files were changed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
