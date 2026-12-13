"""ThaliScan - Step 2: build the training dataset from the chosen Khana dishes.

Run from the ThaliScan project folder:
    .venv/bin/python make_subset.py data/khana

What it does
  - takes the dishes listed in DISHES below
  - per dish, shuffles the images (fixed seed, so the result is reproducible) and keeps
    the first IMAGES_PER_DISH that open correctly and are not duplicates
  - splits them 70% train / 15% val / 15% test
  - COPIES them into dataset/<split>/<dish>/ with a proper file extension
    (.jpg / .png), because TensorFlow's image loader skips files without one
  - writes dataset/manifest.csv (where every image came from) and
    reports/subset_grid.png (sample training images per dish)

What it never does
  - it never changes, moves or deletes anything in data/khana
  - it refuses to run if dataset/ already exists, so nothing is mixed or overwritten
"""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import io
import random
import sys

from PIL import Image, ImageOps
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- Choices (edit here if you want different dishes) ----------------
DISHES = [
    "biryani", "masala dosa", "idli", "pav bhaji", "samosa", "seekh kebab",
    "gulab jamun", "kulfi", "vada pav", "steamed momo", "dhokla", "jalebi",
]
IMAGES_PER_DISH = 950          # same number for every dish (balanced classes)
SPLIT = {"train": 0.70, "val": 0.15}   # the rest (15%) goes to test
MIN_SIDE = 100                 # skip images smaller than this (pixels)
SEED = 42

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dataset"
REPORTS = ROOT / "reports"


def sniff_format(path):
    with path.open("rb") as f:
        head = f.read(12)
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


def find_dish_root(base):
    """The folder whose sub-folders are the dish names."""
    for folder in [base] + sorted(p for p in base.rglob("*") if p.is_dir()):
        names = {c.name for c in folder.iterdir() if c.is_dir()}
        if sum(d in names for d in DISHES) >= len(DISHES) // 2:
            return folder
    raise FileNotFoundError(f"Could not find the dish folders inside {base}")


def folder_name(dish):
    return dish.replace(" ", "_")


def main():
    if len(sys.argv) != 2:
        print("Usage: .venv/bin/python make_subset.py <folder you extracted Khana into>")
        sys.exit(1)
    base = Path(sys.argv[1]).expanduser().resolve()
    if OUT.exists():
        raise FileExistsError(f"{OUT} already exists. Rename or remove it first; nothing was changed.")
    dish_root = find_dish_root(base)
    missing = [d for d in DISHES if not (dish_root / d).is_dir()]
    if missing:
        raise FileNotFoundError(f"These dishes were not found in {dish_root}: {missing}")
    print(f"Reading from: {dish_root}")
    print(f"Dishes: {len(DISHES)}, keeping {IMAGES_PER_DISH} images each\n")

    rng = random.Random(SEED)
    seen_hashes = {}
    manifest = []
    skipped = Counter()

    for dish in DISHES:
        files = sorted(p for p in (dish_root / dish).iterdir() if p.is_file() and not p.name.startswith("."))
        rng.shuffle(files)
        kept = []
        for src in files:
            if len(kept) == IMAGES_PER_DISH:
                break
            fmt = sniff_format(src)
            if fmt is None:
                skipped["not an image"] += 1
                continue
            data = src.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                skipped["duplicate (same file already kept)"] += 1
                continue
            try:
                with Image.open(io.BytesIO(data)) as im:
                    im.load()
                    im = ImageOps.exif_transpose(im)
                    width, height = im.size
                    if min(width, height) < MIN_SIDE:
                        skipped[f"smaller than {MIN_SIDE}px"] += 1
                        continue
                    if fmt in ("jpeg", "png"):
                        out_bytes, ext = data, ".jpg" if fmt == "jpeg" else ".png"
                    else:  # webp / gif / bmp -> jpg, which TensorFlow can read
                        buf = io.BytesIO()
                        im.convert("RGB").save(buf, "JPEG", quality=95)
                        out_bytes, ext = buf.getvalue(), ".jpg"
            except Exception:  # noqa: BLE001 - any decode failure means unusable
                skipped["broken / unreadable"] += 1
                continue
            seen_hashes[digest] = dish
            kept.append((src, out_bytes, ext, fmt, digest, width, height))

        if len(kept) < IMAGES_PER_DISH:
            raise RuntimeError(f"Only {len(kept)} usable images for '{dish}' (need {IMAGES_PER_DISH}). "
                               "Lower IMAGES_PER_DISH or pick another dish. Nothing was written.")

        n_train = round(IMAGES_PER_DISH * SPLIT["train"])
        n_val = round(IMAGES_PER_DISH * SPLIT["val"])
        for i, (src, out_bytes, ext, fmt, digest, width, height) in enumerate(kept):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            manifest.append(dict(split=split, dish=dish, src=src, out_bytes=out_bytes, ext=ext, fmt=fmt,
                                 sha256=digest, width=width, height=height))
        print(f"  {dish:15s} ok  ({len(files)} available)")

    # Everything checked; only now write files.
    rows = []
    counters = Counter()
    for m in manifest:
        counters[(m["split"], m["dish"])] += 1
        name = f"{folder_name(m['dish'])}_{counters[(m['split'], m['dish'])]:04d}{m['ext']}"
        dest = OUT / m["split"] / folder_name(m["dish"]) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(m["out_bytes"])
        rows.append({"file": str(dest.relative_to(ROOT)), "split": m["split"], "dish": m["dish"],
                     "source": str(m["src"].relative_to(base)), "original_format": m["fmt"],
                     "width": m["width"], "height": m["height"], "sha256": m["sha256"]})
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'dish':15s}{'train':>8s}{'val':>8s}{'test':>8s}")
    for dish in DISHES:
        print(f"{dish:15s}" + "".join(f"{counters[(s, dish)]:8d}" for s in ("train", "val", "test")))
    print(f"{'TOTAL':15s}" + "".join(f"{sum(v for (s, _), v in counters.items() if s == sp):8d}"
                                     for sp in ("train", "val", "test")))
    print("\nSkipped while collecting: " + (", ".join(f"{k}: {v}" for k, v in skipped.items()) or "none"))

    REPORTS.mkdir(exist_ok=True)
    per_dish = 6
    fig, axes = plt.subplots(len(DISHES), per_dish, figsize=(per_dish * 1.7, len(DISHES) * 1.85))
    for r, dish in enumerate(DISHES):
        picks = sorted((OUT / "train" / folder_name(dish)).iterdir())[:per_dish]
        for c in range(per_dish):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(picks):
                with Image.open(picks[c]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((220, 220))
                    ax.imshow(im)
            if c == 0:
                ax.set_title(dish, fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(REPORTS / "subset_grid.png", dpi=100)
    plt.close(fig)

    print(f"\nSaved: {OUT}/ (train, val, test), {OUT / 'manifest.csv'}, {REPORTS / 'subset_grid.png'}")
    print("The original Khana download was not changed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
