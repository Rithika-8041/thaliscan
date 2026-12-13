"""ThaliScan - check the project is ready to publish, and prepare deployment files.

Run from the ThaliScan project folder:
    .venv/bin/python verify_release.py

It checks (read-only):
  1. every project file is the LATEST version (SHA-256 fingerprint compared with the delivered copy)
  2. the files the app needs exist, and the model, class list, settings and dish table work together
  3. a test prediction runs
  4. what would be uploaded to GitHub (and that no file is over GitHub's 100 MB limit)
It writes:
  requirements.txt   tensorflow, keras and streamlit pinned to your .venv versions (same model format on
                     Streamlit Cloud); numpy, pandas and pillow left for the server to match its Python
  .gitignore         keeps datasets, caches and .venv out of GitHub
"""
from pathlib import Path
import hashlib
import json
import platform
import sys

ROOT = Path(__file__).resolve().parent

LATEST = {   # file -> SHA-256 of the latest version delivered
    "app.py": "369fb9e88b481832b71531839298f19acd506e85ad47c821c89f9d22b87520e3",
    ".streamlit/config.toml": "dadd9bc5d5120ca4c1648a50c1f0bc54ccf6e0b7fc6bed5bd5dde23fa9ee5f25",
    "thaliscan_core.py": "14916b19c37fc0b1e93dde4de14c4395bd4fc147916448fa7c61780e2a881e3b",
    "calibrate.py": "73da443e8c5e4ed0ac65e147f60ca02a5bc142c105d9c46fb992269a5e673371",
    "train.py": "aba3aa65d134f47497227f856a623286df8601a4ac7b8126184f8641f65c4909",
    "make_dataset_v2.py": "ae2af69181405c81407db0c043ce831eb3bb59c95e343f52f128e35a7022b705",
    "build_dish_info.py": "41e1e6ef639de99d84b3a0881035e51567bb7ab9a7254b202297720f09b92ed7",
    "app_data/dish_info.csv": "f6efe6afabfe2f878e37860db400f95cdd40778f323298806e0a3eba99ff2a4b",
}
NEEDED_BY_APP = ["app.py", "thaliscan_core.py", ".streamlit/config.toml", "app_data/dish_info.csv",
                 "models/thaliscan_cnn.keras", "models/class_names.json", "models/preprocess.json",
                 "models/app_config.json"]
IGNORE_DIRS = {".venv", "data", "dataset", "dataset_v2", "training_work", "my_photos", "__pycache__", ".git"}
IGNORE_SUFFIXES = {".xlsx", ".zip", ".tar", ".gz", ".pyc"}
GITIGNORE = """# Large or local-only files: never upload
.venv/
data/
dataset/
dataset_v2/
training_work/
my_photos/
__pycache__/
*.pyc
*.xlsx
*.zip
*.tar.gz
.DS_Store
"""

problems = []


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


print("1) Latest versions")
for rel, expected in LATEST.items():
    p = ROOT / rel
    if not p.exists():
        status = "MISSING"
        problems.append(f"{rel} is missing")
    elif sha256(p) == expected:
        status = "OK (latest)"
    else:
        status = "DIFFERENT - not the latest version"
        problems.append(f"{rel} is not the latest version: download it again from the chat")
    print(f"   {rel:28s} {status}")

print("\n2) Files the app needs")
for rel in NEEDED_BY_APP:
    p = ROOT / rel
    ok = p.exists()
    print(f"   {rel:28s} {'OK, ' + size(p.stat().st_size) if ok else 'MISSING'}")
    if not ok:
        problems.append(f"{rel} is missing (app needs it)")

print("\n3) Model, settings and dish table together")
try:
    from PIL import Image
    from thaliscan_core import ThaliScan
    scanner = ThaliScan()
    dishes = [c for c in scanner.class_names if c not in ("not_food", "other_food")]
    missing_info = [c for c in dishes if c not in scanner.dish_info]
    print(f"   classes in model: {len(scanner.class_names)}  |  shown to users: {len(scanner.output_names)}"
          f"  |  merged groups: {scanner.groups or 'none'}")
    print(f"   confidence threshold: {scanner.threshold}  |  image size: {scanner.image_size}px")
    if missing_info:
        problems.append(f"dish_info.csv has no row for: {missing_info}")
        print(f"   dish_info.csv missing rows for: {missing_info}")
    else:
        print("   dish_info.csv covers every dish: OK")
    result = scanner.predict(Image.new("RGB", (640, 480), (200, 160, 90)))
    print(f"   test prediction ran: OK (result type '{result.kind}')")
except Exception as exc:  # noqa: BLE001
    problems.append(f"app check failed: {exc}")
    print(f"   FAILED: {exc}")

print("\n4) Package versions -> requirements.txt")
try:
    import importlib.metadata as md
    versions = {name: md.version(name) for name in ("tensorflow", "keras", "streamlit", "numpy", "pandas", "pillow")}
    print(f"   Python {platform.python_version()} | " + " | ".join(f"{k} {v}" for k, v in versions.items()))
    req = (f"tensorflow=={versions['tensorflow']}\nkeras=={versions['keras']}\n"
           f"streamlit=={versions['streamlit']}\nnumpy\npandas\npillow\n")
    (ROOT / "requirements.txt").write_text(req, encoding="utf-8")
    print("   requirements.txt written (tensorflow/keras/streamlit pinned to match your Mac)")
except Exception as exc:  # noqa: BLE001
    problems.append(f"could not read package versions: {exc}")

(ROOT / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
print("\n5) .gitignore written (datasets, caches and .venv stay off GitHub)")

print("\n6) What GitHub will receive")
upload, total = [], 0
for p in sorted(ROOT.rglob("*")):
    rel = p.relative_to(ROOT)
    if not p.is_file() or rel.parts[0] in IGNORE_DIRS or any(part in IGNORE_DIRS for part in rel.parts):
        continue
    if p.suffix.lower() in IGNORE_SUFFIXES or p.name == ".DS_Store" or p.name.endswith(".tar.gz"):
        continue
    upload.append((rel, p.stat().st_size))
    total += p.stat().st_size
for rel, n in upload:
    flag = "  <-- over GitHub's 100 MB limit" if n > 100 * 1024 * 1024 else ""
    print(f"   {str(rel):45s} {size(n):>8s}{flag}")
    if flag:
        problems.append(f"{rel} is too big for GitHub")
print(f"   total: {len(upload)} files, {size(total)}")

print("\n" + ("READY: everything checks out." if not problems else "NOT READY:\n - " + "\n - ".join(problems)))
sys.exit(0 if not problems else 1)
