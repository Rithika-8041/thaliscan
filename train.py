"""ThaliScan - Step 3: train the CNN from scratch on dataset_v2 (40 classes).

Run from the ThaliScan project folder:
    .venv/bin/python train.py

Safe to stop and restart: if training is interrupted (Ctrl+C, laptop sleeps, crash),
run the same command again and it continues from the last finished epoch.

Design (based on what went wrong in RustBust):
  - BatchNormalization + GlobalAveragePooling instead of Flatten -> stable training,
    ~2M weights in total instead of millions in one Dense layer
  - augmentation for real phone photos (angle, zoom, framing, lighting); applied only while
    training (Keras switches these layers off automatically for val/test/app predictions)
  - learning rate halves when validation stops improving; early stopping keeps the best epoch
  - label smoothing, so confidence scores are less extreme (helps "not sure" handling)
  - images are center-cropped to a square and resized, the same way the app will do it
  - the test split is used ONCE, after training, never to choose anything

Outputs (in models/ and reports/):
  models/thaliscan_cnn.keras        best model (by validation loss)
  models/class_names.json           class order of the model outputs
  models/preprocess.json            image size / crop settings the app must use
  reports/training_curves.png       accuracy and loss per epoch
  reports/test_report.txt           per-class precision / recall / F1 on the test split
  reports/confusion_matrix.png      40 x 40 confusion matrix (test split)
  reports/test_predictions.csv      every test image with its prediction and confidence
  reports/experiment_log.csv        one row per finished training run
"""
from datetime import datetime
from pathlib import Path
import csv
import json
import shutil
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_v2"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
WORK = ROOT / "training_work"          # resume state + image cache (safe to delete after training)

IMAGE_SIZE = 128              # 160 is a bit more accurate but ~1.6x slower
BATCH_SIZE = 32
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 8
LR_PATIENCE = 3
LEARNING_RATE = 1e-3
LABEL_SMOOTHING = 0.1
SEED = 42
REJECT_CLASSES = ("not_food", "other_food")


def build_model(num_classes):
    augment = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08, fill_mode="reflect"),        # about +/-30 degrees
        layers.RandomZoom((-0.2, 0.1), fill_mode="reflect"),     # zoom in up to 20%, out 10%
        layers.RandomTranslation(0.08, 0.08, fill_mode="reflect"),
        layers.RandomBrightness(0.15, value_range=(0, 255)),
        layers.RandomContrast(0.2),
    ], name="augmentation")

    def conv_block(x, filters):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        return layers.MaxPooling2D()(x)

    inputs = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="image_0_255")
    x = augment(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 192, 256):
        x = conv_block(x, filters)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="thaliscan_cnn")


def load_split(name, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        DATA / name, image_size=(IMAGE_SIZE, IMAGE_SIZE), batch_size=BATCH_SIZE,
        label_mode="categorical", crop_to_aspect_ratio=True, shuffle=shuffle, seed=SEED)


def as_cached(ds, name):
    """Decode + resize once, keep uint8 copies on disk; later epochs read the small cache."""
    cache_file = WORK / f"cache_{name}_{IMAGE_SIZE}"
    return (ds.map(lambda x, y: (tf.cast(tf.round(x), tf.uint8), y), num_parallel_calls=tf.data.AUTOTUNE)
            .cache(str(cache_file))
            .map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE))


class EpochTimer(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        minutes = (time.time() - self.start) / 60
        print(f"  (epoch {epoch + 1} took {minutes:.1f} min)")


def evaluate_on_test(model, test_ds, class_names):
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    probs = model.predict(test_ds, verbose=1)
    y_true = np.concatenate([y.numpy().argmax(1) for _, y in test_ds])
    y_pred = probs.argmax(1)
    conf = probs.max(1)
    top3 = (np.argsort(probs, axis=1)[:, -3:] == y_true[:, None]).any(axis=1)

    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3, zero_division=0)

    idx = {c: i for i, c in enumerate(class_names)}
    reject = [idx[c] for c in REJECT_CLASSES if c in idx]
    is_reject_true = np.isin(y_true, reject)
    is_reject_pred = np.isin(y_pred, reject)
    dish_rejected = float(is_reject_pred[~is_reject_true].mean()) if (~is_reject_true).any() else 0.0
    unknown_caught = float(is_reject_pred[is_reject_true].mean()) if is_reject_true.any() else 0.0
    dish_mask = ~is_reject_true
    dish_acc = float((y_pred[dish_mask] == y_true[dish_mask]).mean())

    summary = (
        f"Test images: {len(y_true)}\n"
        f"Accuracy (all 40 classes):         {100 * acc:.2f}%\n"
        f"Top-3 accuracy:                    {100 * top3.mean():.2f}%\n"
        f"Macro F1:                          {100 * macro_f1:.2f}%\n"
        f"Accuracy on the 38 dishes only:    {100 * dish_acc:.2f}%\n"
        f"Unknown photos caught (other_food/not_food predicted as one of those two): {100 * unknown_caught:.2f}%\n"
        f"Real dishes wrongly rejected as other_food/not_food: {100 * dish_rejected:.2f}%\n"
    )
    (REPORTS / "test_report.txt").write_text(summary + "\n" + report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("ThaliScan - test confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=110)
    plt.close(fig)

    files = test_ds.file_paths if hasattr(test_ds, "file_paths") else [""] * len(y_true)
    with (REPORTS / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "actual", "predicted", "confidence", "correct"])
        for path, t, p, c in zip(files, y_true, y_pred, conf):
            writer.writerow([Path(path).relative_to(ROOT) if path else "", class_names[t], class_names[p],
                             f"{c:.4f}", int(t == p)])

    # Most-confused pairs, to read the confusion matrix more easily
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], class_names[i], class_names[j]) for i in range(len(class_names))
                    for j in range(len(class_names)) if off[i, j] > 0), reverse=True)[:10]
    summary += "\nMost common mix-ups (actual -> predicted, count out of 143):\n" + "\n".join(
        f"  {a} -> {b}: {n}" for n, a, b in pairs)
    return summary, {"test_accuracy": round(100 * acc, 2), "test_top3": round(100 * float(top3.mean()), 2),
                     "test_macro_f1": round(100 * macro_f1, 2), "dish_accuracy": round(100 * dish_acc, 2),
                     "unknown_caught": round(100 * unknown_caught, 2),
                     "dishes_wrongly_rejected": round(100 * dish_rejected, 2)}


def main():
    for split in ("train", "val", "test"):
        if not (DATA / split).is_dir():
            raise FileNotFoundError(f"Missing {DATA / split}. Run make_dataset_v2.py first.")
    for folder in (MODELS, REPORTS, WORK):
        folder.mkdir(exist_ok=True)
    for lock in WORK.glob("*.lockfile"):          # left behind if a run stopped mid-caching
        lock.unlink()
    tf.keras.utils.set_random_seed(SEED)

    train_raw = load_split("train", shuffle=True)
    val_raw = load_split("val", shuffle=False)
    test_raw = load_split("test", shuffle=False)
    class_names = train_raw.class_names
    if val_raw.class_names != class_names or test_raw.class_names != class_names:
        raise ValueError("train/val/test have different class folders.")
    print(f"\n{len(class_names)} classes: {class_names}\n")

    (MODELS / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    (MODELS / "preprocess.json").write_text(json.dumps({
        "image_size": IMAGE_SIZE, "crop": "center square (crop_to_aspect_ratio=True)",
        "input_range": "0-255 RGB floats (the model rescales internally)",
        "interpolation": "bilinear"}, indent=2), encoding="utf-8")

    train_ds = as_cached(train_raw, "train")
    val_ds = as_cached(val_raw, "val")

    model = build_model(len(class_names))
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
                  metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(3, name="top3")])
    model.summary()

    best_path = MODELS / "thaliscan_cnn.keras"
    history_csv = REPORTS / "training_history.csv"
    resuming = (WORK / "backup").exists()
    if resuming:
        print("Resuming the interrupted run from its last finished epoch.")
    else:
        history_csv.unlink(missing_ok=True)      # fresh run: start a new history
    callbacks = [
        tf.keras.callbacks.BackupAndRestore(str(WORK / "backup")),
        tf.keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=LR_PATIENCE,
                                             min_lr=1e-5, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOP_PATIENCE,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.CSVLogger(str(history_csv), append=True),
        EpochTimer(),
    ]
    print("\nFirst epoch is slower: it decodes all images once and builds the cache.")
    model.fit(train_ds, validation_data=val_ds, epochs=MAX_EPOCHS, callbacks=callbacks, verbose=1)

    # Curves from the CSV log (complete even if training was resumed)
    with history_csv.open(encoding="utf-8") as f:
        by_epoch = {int(r["epoch"]): r for r in csv.DictReader(f)}   # a resumed epoch keeps its last row
    rows = [by_epoch[e] for e in sorted(by_epoch)]
    epochs_run = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, metric in zip(axes, ("accuracy", "loss")):
        ax.plot([float(r[metric]) for r in rows], label=f"training {metric}")
        ax.plot([float(r[f"val_{metric}"]) for r in rows], label=f"validation {metric}")
        ax.set_xlabel("epoch")
        ax.set_title(metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "training_curves.png", dpi=110)
    plt.close(fig)

    print("\nEvaluating the best model on the TEST split (used once, never for choices) ...")
    best = tf.keras.models.load_model(best_path)
    test_ds = load_split("test", shuffle=False)
    summary, metrics = evaluate_on_test(best, test_ds, class_names)
    print("\n" + summary)

    best_val = min(rows, key=lambda r: float(r["val_loss"]))
    log_row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "image_size": IMAGE_SIZE,
               "epochs_run": epochs_run, "best_epoch": int(best_val["epoch"]) + 1,
               "best_val_accuracy": round(100 * float(best_val["val_accuracy"]), 2),
               **metrics, "tensorflow": tf.__version__}
    log_path = REPORTS / "experiment_log.csv"
    new = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_row))
        if new:
            writer.writeheader()
        writer.writerow(log_row)

    shutil.rmtree(WORK / "backup", ignore_errors=True)   # finished: no resume state needed
    print(f"\nSaved model: {best_path}")
    print("Reports: reports/test_report.txt, confusion_matrix.png, training_curves.png, test_predictions.csv")
    print("You can delete the training_work/ folder now (image cache) to free disk space.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue from the last finished epoch.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
