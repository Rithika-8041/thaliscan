"""ThaliScan - Step 2b: build the 38-dish dataset with "other_food" and "not_food".

Run from the ThaliScan project folder:
    .venv/bin/python make_dataset_v2.py data/khana data/food5k

(The second folder is where you extracted Food-5K. It is used for the "not_food" class.)

Classes (40, every class has exactly IMAGES_PER_CLASS images):
  - 38 dishes: every Khana dish with at least IMAGES_PER_CLASS images
  - other_food: Khana dishes that are NOT among the 38 (images spread evenly across them)
  - not_food:   non-food photos from Food-5K (file names starting with "0_")

Splits: 70% train / 15% val / 15% test per class.
  For other_food the split is by DISH: the dishes used for val and test never appear in
  train, so the test really checks "can it reject a dish it has never seen?".

Safety:
  - never changes data/khana or the Food-5K folder (files are only read and copied)
  - checks everything first; writes only if all classes have enough usable images
  - writes to dataset_v2/ and refuses to run if it already exists (dataset/ is left alone)
"""
from collections import Counter, defaultdict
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

IMAGES_PER_CLASS = 950
SPLIT_FRACTIONS = (0.70, 0.15)   # train, val; test gets the rest
OTHER_DISH_FRACTIONS = (0.70, 0.15)  # share of leftover DISHES used for train, val; rest test
MIN_SIDE = 100
SEED = 42

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dataset_v2"
REPORTS = ROOT / "reports"
SPLITS = ("train", "val", "test")


def sniff_format(path):
    try:
        with path.open("rb") as f:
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


class Collector:
    """Checks images and remembers which exact files were already taken (by SHA-256)."""

    def __init__(self):
        self.seen = set()
        self.skipped = Counter()

    def check(self, path):
        fmt = sniff_format(path)
        if fmt is None:
            self.skipped["not an image"] += 1
            return None
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in self.seen:
            self.skipped["exact duplicate"] += 1
            return None
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                width, height = ImageOps.exif_transpose(im).size
        except Exception:  # noqa: BLE001
            self.skipped["broken / unreadable"] += 1
            return None
        if min(width, height) < MIN_SIDE:
            self.skipped[f"smaller than {MIN_SIDE}px"] += 1
            return None
        self.seen.add(digest)
        return {"src": path, "fmt": fmt, "sha256": digest, "width": width, "height": height}


def list_files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))


def split_sizes(n):
    n_train = round(n * SPLIT_FRACTIONS[0])
    n_val = round(n * SPLIT_FRACTIONS[1])
    return {"train": n_train, "val": n_val, "test": n - n_train - n_val}


def find_dish_root(base):
    for folder in [base] + sorted(p for p in base.rglob("*") if p.is_dir()):
        subdirs = [c for c in folder.iterdir() if c.is_dir()]
        if len(subdirs) >= 20:
            return folder
    raise FileNotFoundError(f"Could not find the folder of dish sub-folders inside {base}")


def take(collector, files, n, rng):
    """Shuffle files and keep the first n usable ones."""
    files = list(files)
    rng.shuffle(files)
    kept = []
    for p in files:
        if len(kept) == n:
            break
        item = collector.check(p)
        if item:
            kept.append(item)
    return kept


def write_image(item, dest_stem):
    data = item["src"].read_bytes()
    if item["fmt"] in ("jpeg", "png"):
        ext = ".jpg" if item["fmt"] == "jpeg" else ".png"
        dest = dest_stem.with_suffix(ext)
        dest.write_bytes(data)
    else:
        dest = dest_stem.with_suffix(".jpg")
        with Image.open(io.BytesIO(data)) as im:
            ImageOps.exif_transpose(im).convert("RGB").save(dest, "JPEG", quality=95)
    return dest


def main():
    if len(sys.argv) != 3:
        print("Usage: .venv/bin/python make_dataset_v2.py <khana folder> <food-5k folder>")
        sys.exit(1)
    khana = Path(sys.argv[1]).expanduser().resolve()
    food5k = Path(sys.argv[2]).expanduser().resolve()
    for p in (khana, food5k):
        if not p.is_dir():
            raise FileNotFoundError(f"Folder not found: {p}")
    if OUT.exists():
        raise FileExistsError(f"{OUT} already exists. Rename or remove it first; nothing was changed.")

    rng = random.Random(SEED)
    collector = Collector()
    dish_root = find_dish_root(khana)
    all_dishes = {d.name: list_files(d) for d in sorted(dish_root.iterdir()) if d.is_dir()}
    targets = sorted(d for d, f in all_dishes.items() if len(f) >= IMAGES_PER_CLASS)
    leftovers = sorted(d for d in all_dishes if d not in targets)
    print(f"Khana dishes: {len(all_dishes)} -> {len(targets)} dish classes "
          f"(>= {IMAGES_PER_CLASS} images), {len(leftovers)} dishes go into other_food\n")

    plan = defaultdict(dict)   # plan[class][split] = list of items

    # 1) The dish classes
    sizes = split_sizes(IMAGES_PER_CLASS)
    for dish in targets:
        kept = take(collector, all_dishes[dish], IMAGES_PER_CLASS, rng)
        if len(kept) < IMAGES_PER_CLASS:
            raise RuntimeError(f"'{dish}' has only {len(kept)} usable images (need {IMAGES_PER_CLASS}). "
                               "Lower IMAGES_PER_CLASS. Nothing was written.")
        plan[dish]["train"] = kept[:sizes["train"]]
        plan[dish]["val"] = kept[sizes["train"]:sizes["train"] + sizes["val"]]
        plan[dish]["test"] = kept[sizes["train"] + sizes["val"]:]
        print(f"  {dish:22s} ok")

    # 2) other_food: split the leftover DISHES, then spread images evenly across them
    shuffled = list(leftovers)
    rng.shuffle(shuffled)
    n_tr = round(len(shuffled) * OTHER_DISH_FRACTIONS[0])
    n_va = round(len(shuffled) * OTHER_DISH_FRACTIONS[1])
    other_dishes = {"train": sorted(shuffled[:n_tr]), "val": sorted(shuffled[n_tr:n_tr + n_va]),
                    "test": sorted(shuffled[n_tr + n_va:])}
    for split in SPLITS:
        need = sizes[split]
        pools = {d: list(all_dishes[d]) for d in other_dishes[split]}
        for files in pools.values():
            rng.shuffle(files)
        kept = []
        # round-robin: one image from each dish in turn, so every dish contributes equally
        while len(kept) < need and any(pools.values()):
            for d in other_dishes[split]:
                if len(kept) == need:
                    break
                while pools[d]:
                    item = collector.check(pools[d].pop())
                    if item:
                        item["source_dish"] = d
                        kept.append(item)
                        break
        if len(kept) < need:
            raise RuntimeError(f"other_food/{split}: only {len(kept)} usable images (need {need}).")
        plan["other_food"][split] = kept
    print(f"  {'other_food':22s} ok  (train dishes {len(other_dishes['train'])}, "
          f"val dishes {len(other_dishes['val'])}, test dishes {len(other_dishes['test'])})")

    # 3) not_food from Food-5K (ClassID 0 = non-food)
    # Original EPFL release: non-food files are named 0_<id>.jpg.
    # Some mirrors (e.g. Kaggle) instead use a folder named non_food / non-food / nonfood.
    def is_nonfood(p):
        folders = {part.lower().replace("-", "_").replace(" ", "_") for part in p.parts[:-1]}
        return (p.name.startswith("0_")
                or bool(folders & {"non_food", "nonfood", "not_food"}))

    nonfood = sorted(p for p in food5k.rglob("*") if p.is_file() and not p.name.startswith(".")
                     and "__MACOSX" not in p.parts and is_nonfood(p))
    if not nonfood:
        raise FileNotFoundError(f"No non-food images found in {food5k} "
                                "(expected files named 0_*.jpg or a folder named non_food)")
    kept = take(collector, nonfood, IMAGES_PER_CLASS, rng)
    if len(kept) < IMAGES_PER_CLASS:
        raise RuntimeError(f"not_food: only {len(kept)} usable images (need {IMAGES_PER_CLASS}).")
    plan["not_food"]["train"] = kept[:sizes["train"]]
    plan["not_food"]["val"] = kept[sizes["train"]:sizes["train"] + sizes["val"]]
    plan["not_food"]["test"] = kept[sizes["train"] + sizes["val"]:]
    print(f"  {'not_food':22s} ok  ({len(nonfood)} non-food images available)")

    # 4) Everything checked: write files
    print("\nCopying images ...")
    rows = []
    for cls in sorted(plan):
        folder = cls.replace(" ", "_")
        for split in SPLITS:
            out_dir = OUT / split / folder
            out_dir.mkdir(parents=True, exist_ok=True)
            for i, item in enumerate(plan[cls][split], 1):
                dest = write_image(item, out_dir / f"{folder}_{i:04d}")
                source_root = food5k if cls == "not_food" else khana
                rows.append({"file": str(dest.relative_to(ROOT)), "split": split, "class": folder,
                             "source_dish": item.get("source_dish", cls if cls != "not_food" else ""),
                             "source": str(item["src"].relative_to(source_root)),
                             "original_format": item["fmt"], "width": item["width"],
                             "height": item["height"], "sha256": item["sha256"]})
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "other_food_dishes.txt").open("w", encoding="utf-8") as f:
        for split in SPLITS:
            f.write(f"{split}: {', '.join(other_dishes[split])}\n")

    classes = sorted(plan)
    print(f"\nClasses: {len(classes)}  (38 dishes + other_food + not_food expected)")
    counts = Counter((r["split"], r["class"]) for r in rows)
    per_split = {s: sum(v for (sp, _), v in counts.items() if sp == s) for s in SPLITS}
    first = classes[0].replace(" ", "_")
    print(f"Images per class: train {counts[('train', first)]}, val {counts[('val', first)]}, "
          f"test {counts[('test', first)]}  (same for every class)")
    print(f"Totals: train {per_split['train']}, val {per_split['val']}, test {per_split['test']}, "
          f"all {len(rows)}")
    uneven = {c for c in classes for s in SPLITS if counts[(s, c.replace(' ', '_'))] != sizes[s]}
    print("Balance check: " + ("OK, every class has the same counts" if not uneven else f"UNEVEN: {uneven}"))
    print("other_food dishes per split are listed in dataset_v2/other_food_dishes.txt")
    print("Skipped while collecting: " + (", ".join(f"{k}: {v}" for k, v in collector.skipped.items()) or "none"))

    # 5) Preview grid: 4 training images per class, 2 classes per row
    REPORTS.mkdir(exist_ok=True)
    per_class, classes_per_row = 4, 2
    n_rows = (len(classes) + classes_per_row - 1) // classes_per_row
    fig, axes = plt.subplots(n_rows, per_class * classes_per_row,
                             figsize=(per_class * classes_per_row * 1.25, n_rows * 1.35))
    for ax in axes.flat:
        ax.axis("off")
    for k, cls in enumerate(classes):
        folder = cls.replace(" ", "_")
        picks = sorted((OUT / "train" / folder).iterdir())[:per_class]
        r, c0 = divmod(k, classes_per_row)
        for j, p in enumerate(picks):
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((160, 160))
                axes[r, c0 * per_class + j].imshow(im)
        axes[r, c0 * per_class].set_title(folder, fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(REPORTS / "dataset_v2_grid.png", dpi=100)
    plt.close(fig)

    print(f"\nSaved: {OUT}/ (train, val, test), manifest.csv, {REPORTS / 'dataset_v2_grid.png'}")
    print("Khana and Food-5K folders were not changed. dataset/ (the 12-dish version) was not touched.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
