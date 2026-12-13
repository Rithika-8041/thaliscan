"""ThaliScan - Step 4: calibrate the app settings on the VALIDATION split, then report the test split once.

Run from the ThaliScan project folder (after train.py):
    .venv/bin/python calibrate.py

Two decisions, each made with a rule fixed in advance and using validation images only:
  1. Pizza merge: chicken / margherita / paneer pizza are shown as one "Pizza" result if, on validation,
     more than MERGE_IF_CONFUSED of pizza photos are predicted as a DIFFERENT pizza type.
     (Merging = adding the three probabilities together; no retraining.)
  2. Confidence threshold: the lowest value (0.30 to 0.95) at which at least TARGET_PRECISION of the
     dishes the app names are correct, while at least MIN_DISH_NAMED of real dish photos still get a name.
     If no value meets both, the highest value that still names MIN_DISH_NAMED of dish photos is used.

Writes:
  models/app_config.json           settings the app reads (threshold, merged groups)
  reports/calibration_report.txt   the validation tables behind both decisions + the final test results
Never retrains or changes the model.
"""
from pathlib import Path
import json
import sys

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_v2"
MODEL = ROOT / "models" / "thaliscan_cnn.keras"
CLASS_NAMES = ROOT / "models" / "class_names.json"
PREPROCESS = ROOT / "models" / "preprocess.json"
OUT_CONFIG = ROOT / "models" / "app_config.json"
OUT_REPORT = ROOT / "reports" / "calibration_report.txt"

REJECT = {"not_food", "other_food"}
CANDIDATE_GROUPS = {"pizza": ["chicken_pizza", "margherita_pizza", "paneer_pizza"]}
MERGE_IF_CONFUSED = 0.20
TARGET_PRECISION = 0.90
MIN_DISH_NAMED = 0.60     # safeguard: at least this share of real dish photos must still get a name
THRESHOLDS = [round(t, 2) for t in np.arange(0.30, 0.951, 0.05)]


def predict_split(model, split, image_size):
    ds = tf.keras.utils.image_dataset_from_directory(
        DATA / split, image_size=(image_size, image_size), batch_size=64, label_mode="int",
        crop_to_aspect_ratio=True, shuffle=False, verbose=False)
    probs = model.predict(ds, verbose=1)
    labels = np.concatenate([y.numpy() for _, y in ds])
    return probs, labels, ds.class_names


def merge(probs, labels, class_names, groups):
    """Add up the probabilities of grouped classes; relabel their images to the group."""
    new_names, columns = [], []
    grouped = {m for members in groups.values() for m in members}
    for g, members in groups.items():
        new_names.append(g)
        columns.append([class_names.index(m) for m in members])
    for i, c in enumerate(class_names):
        if c not in grouped:
            new_names.append(c)
            columns.append([i])
    order = sorted(range(len(new_names)), key=lambda k: new_names[k])
    new_names = [new_names[k] for k in order]
    columns = [columns[k] for k in order]
    new_probs = np.stack([probs[:, cols].sum(axis=1) for cols in columns], axis=1)
    old_to_new = {}
    for k, cols in enumerate(columns):
        for i in cols:
            old_to_new[i] = k
    new_labels = np.array([old_to_new[l] for l in labels])
    return new_probs, new_labels, new_names


def outcomes(probs, labels, names, threshold):
    """What the app would show for every image at this threshold."""
    reject_idx = [names.index(c) for c in REJECT if c in names]
    pred = probs.argmax(1)
    conf = probs.max(1)
    is_dish_img = ~np.isin(labels, reject_idx)
    named = (conf >= threshold) & ~np.isin(pred, reject_idx)          # app names a dish
    correct_named = named & (pred == labels)
    unsure = conf < threshold
    rejected = (conf >= threshold) & np.isin(pred, reject_idx)
    dish_named = named[is_dish_img].sum()
    return {
        "threshold": threshold,
        "precision": correct_named[is_dish_img].sum() / max(1, dish_named),   # named dishes that are right
        "dish_answered": named[is_dish_img].mean(),                            # dish photos that get a name
        "dish_correct": correct_named[is_dish_img].mean(),                     # dish photos named correctly
        "dish_unsure": unsure[is_dish_img].mean(),
        "dish_rejected": rejected[is_dish_img].mean(),
        "unknown_caught": (rejected | unsure)[~is_dish_img].mean() if (~is_dish_img).any() else float("nan"),
        "unknown_named": named[~is_dish_img].mean() if (~is_dish_img).any() else float("nan"),
    }


def table(rows):
    head = (f"{'thr':>5} {'named right':>11} {'dish named':>10} {'dish right':>10} {'dish unsure':>11} "
            f"{'dish rej.':>9} {'unknown caught':>14} {'unknown named':>13}")
    lines = [head]
    for r in rows:
        lines.append(f"{r['threshold']:5.2f} {100*r['precision']:10.1f}% {100*r['dish_answered']:9.1f}% "
                     f"{100*r['dish_correct']:9.1f}% {100*r['dish_unsure']:10.1f}% {100*r['dish_rejected']:8.1f}% "
                     f"{100*r['unknown_caught']:13.1f}% {100*r['unknown_named']:12.1f}%")
    return "\n".join(lines)


def main():
    for p in (MODEL, CLASS_NAMES, PREPROCESS, DATA / "val", DATA / "test"):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
    image_size = json.loads(PREPROCESS.read_text())["image_size"]
    class_names = json.loads(CLASS_NAMES.read_text())
    model = tf.keras.models.load_model(MODEL)
    report = []

    print("Predicting the validation split ...")
    v_probs, v_labels, v_names = predict_split(model, "val", image_size)
    if v_names != class_names:
        raise ValueError("Validation folders do not match models/class_names.json")

    # ---- Decision 1: merge groups? (validation only)
    groups = {}
    report.append("DECISION 1 - merge similar classes (validation split)\n")
    for g, members in CANDIDATE_GROUPS.items():
        if not all(m in class_names for m in members):
            continue
        idx = [class_names.index(m) for m in members]
        in_group = np.isin(v_labels, idx)
        pred = v_probs.argmax(1)
        wrong_type = (np.isin(pred, idx) & (pred != v_labels))[in_group].mean()
        decision = wrong_type > MERGE_IF_CONFUSED
        report.append(f"  {g}: {100*wrong_type:.1f}% of {in_group.sum()} pizza photos were predicted as a different "
                      f"pizza type (rule: merge if > {100*MERGE_IF_CONFUSED:.0f}%) -> {'MERGE' if decision else 'keep separate'}")
        if decision:
            groups[g] = members
    mv_probs, mv_labels, m_names = merge(v_probs, v_labels, class_names, groups)

    # ---- Decision 2: threshold (validation only)
    rows = [outcomes(mv_probs, mv_labels, m_names, t) for t in THRESHOLDS]
    usable = [r for r in rows if r["dish_answered"] >= MIN_DISH_NAMED]
    passing = [r for r in usable if r["precision"] >= TARGET_PRECISION]
    if passing:
        chosen, why = passing[0]["threshold"], "meets both conditions"
    elif usable:
        chosen, why = usable[-1]["threshold"], (f"{100*TARGET_PRECISION:.0f}% precision not reachable while naming "
                                                 f"{100*MIN_DISH_NAMED:.0f}% of dishes; highest threshold that still does")
    else:
        chosen, why = THRESHOLDS[0], "even the lowest threshold names too few dishes; using the lowest"
    report.append(f"\nDECISION 2 - confidence threshold (validation split)\n"
                  f"  Rule: lowest threshold where >= {100*TARGET_PRECISION:.0f}% of named dishes are correct AND\n"
                  f"        >= {100*MIN_DISH_NAMED:.0f}% of real dish photos still get a name.\n"
                  f"  'named right' = of the dishes the app names, how many are correct\n"
                  f"  'dish named/right/unsure/rej.' = share of real dish photos\n"
                  f"  'unknown caught' = other_food/not_food photos shown as not food / unknown / not sure\n")
    report.append(table(rows))
    report.append(f"\n  -> chosen threshold: {chosen:.2f}  ({why})")

    # ---- Final test report (test split used once, with the settings fixed above)
    print("Predicting the test split (once, with the settings already fixed) ...")
    t_probs, t_labels, _ = predict_split(model, "test", image_size)
    mt_probs, mt_labels, _ = merge(t_probs, t_labels, class_names, groups)
    before = outcomes(t_probs, t_labels, class_names, 0.0)
    plain = (mt_probs.argmax(1) == mt_labels).mean()
    final = outcomes(mt_probs, mt_labels, m_names, chosen)
    report.append(f"\nFINAL TEST RESULTS ({len(t_labels):,} test images; settings chosen on validation only)\n")
    report.append(f"  Top-1 accuracy, original 40 classes:            {100*(t_probs.argmax(1) == t_labels).mean():.1f}%")
    report.append(f"  Top-1 accuracy, after merging {', '.join(groups) or 'nothing'}:        {100*plain:.1f}%")
    report.append(f"  With threshold {chosen:.2f}:")
    report.append(f"    named dishes that are correct:                {100*final['precision']:.1f}%")
    report.append(f"    real dish photos named correctly:             {100*final['dish_correct']:.1f}%")
    report.append(f"    real dish photos -> 'not sure':               {100*final['dish_unsure']:.1f}%")
    report.append(f"    real dish photos wrongly rejected as unknown: {100*final['dish_rejected']:.1f}%")
    report.append(f"    unknown photos caught (unknown or not sure):  {100*final['unknown_caught']:.1f}%"
                  f"   (before calibration: {100*before['unknown_caught']:.1f}%)")

    OUT_CONFIG.write_text(json.dumps({"confidence_threshold": chosen, "groups": groups,
                                      "suggestion_min": 0.10}, indent=2), encoding="utf-8")
    OUT_REPORT.parent.mkdir(exist_ok=True)
    OUT_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report))
    print(f"\nSaved: {OUT_CONFIG}, {OUT_REPORT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
