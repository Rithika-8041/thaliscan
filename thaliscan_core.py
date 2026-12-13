"""ThaliScan core: model loading, preprocessing, prediction and dish information.

Kept separate from the Streamlit UI so it can be tested on its own.
Preprocessing matches training exactly (see models/preprocess.json):
centre square crop -> bilinear resize to IMAGE_SIZE -> RGB values 0-255 (the model rescales itself).
"""
from dataclasses import dataclass, field
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "thaliscan_cnn.keras"
CLASS_NAMES_PATH = ROOT / "models" / "class_names.json"
PREPROCESS_PATH = ROOT / "models" / "preprocess.json"
DISH_INFO_PATH = ROOT / "app_data" / "dish_info.csv"
APP_CONFIG_PATH = ROOT / "models" / "app_config.json"     # written by calibrate.py

NOT_FOOD = "not_food"
OTHER_FOOD = "other_food"
REJECT_CLASSES = {NOT_FOOD, OTHER_FOOD}

# Defaults, used only if models/app_config.json (from calibrate.py) is missing.
# A dish is only named when the model's top probability reaches this value.
CONFIDENCE_THRESHOLD = 0.50
# When unsure, only suggest dishes with at least this probability.
SUGGESTION_MIN = 0.10


@dataclass
class Prediction:
    kind: str                      # "dish" | "unsure" | "not_food" | "other_food"
    top: list                      # [(class_name, probability), ...] top 3, all classes
    dish: str | None = None        # class name when kind == "dish"
    confidence: float = 0.0        # top-1 probability
    suggestions: list = field(default_factory=list)   # dish classes to suggest when unsure


def _clean(value):
    """CSV cells -> None for empty / NaN."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


class ThaliScan:
    def __init__(self, model_path=MODEL_PATH, class_names_path=CLASS_NAMES_PATH,
                 preprocess_path=PREPROCESS_PATH, dish_info_path=DISH_INFO_PATH,
                 app_config_path=APP_CONFIG_PATH):
        import tensorflow as tf   # imported here so the UI can show a spinner while it loads

        self.tf = tf
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = json.loads(Path(class_names_path).read_text(encoding="utf-8"))
        settings = json.loads(Path(preprocess_path).read_text(encoding="utf-8"))
        self.image_size = int(settings["image_size"])

        config = {}
        if Path(app_config_path).exists():
            config = json.loads(Path(app_config_path).read_text(encoding="utf-8"))
        self.threshold = float(config.get("confidence_threshold", CONFIDENCE_THRESHOLD))
        self.suggestion_min = float(config.get("suggestion_min", SUGGESTION_MIN))
        self.groups = {g: list(m) for g, m in config.get("groups", {}).items()}

        outputs = self.model.output_shape[-1]
        if outputs != len(self.class_names):
            raise ValueError(f"Model has {outputs} outputs but class_names.json lists {len(self.class_names)}.")
        if tuple(self.model.input_shape[1:3]) != (self.image_size, self.image_size):
            raise ValueError(f"Model expects {self.model.input_shape[1:3]} images, "
                             f"preprocess.json says {self.image_size}.")

        info = pd.read_csv(dish_info_path)
        self.dish_info = {row["class"]: {k: _clean(v) for k, v in row.items()} for _, row in info.iterrows()}

        # Output classes after merging groups (e.g. three pizzas -> "pizza"): probabilities are added up.
        grouped = {m for members in self.groups.values() for m in members}
        unknown = grouped - set(self.class_names)
        if unknown:
            raise ValueError(f"app_config.json groups name unknown classes: {sorted(unknown)}")
        outputs = [(g, [self.class_names.index(m) for m in members]) for g, members in self.groups.items()]
        outputs += [(c, [i]) for i, c in enumerate(self.class_names) if c not in grouped]
        outputs.sort(key=lambda o: o[0])
        self.output_names = [name for name, _ in outputs]
        self.output_columns = [cols for _, cols in outputs]
        for g, members in self.groups.items():
            self.dish_info[g] = self._group_info(g, members)

    # ---------- images ----------
    def preprocess(self, image: Image.Image) -> np.ndarray:
        """PIL image -> (1, H, W, 3) float32 array, prepared exactly like the training images."""
        image = ImageOps.exif_transpose(image)          # phone photos store rotation in EXIF
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, image)
        image = image.convert("RGB")
        array = np.asarray(image, dtype=np.float32)
        # Same centre-crop + bilinear resize Keras used for training (crop_to_aspect_ratio=True)
        array = self.tf.keras.preprocessing.image.smart_resize(
            array, (self.image_size, self.image_size), interpolation="bilinear")
        return np.asarray(array, dtype=np.float32)[None, ...]

    def model_view(self, image: Image.Image, size: int = 512) -> Image.Image:
        """The centred square crop the model looks at (for display)."""
        image = ImageOps.exif_transpose(image).convert("RGB")
        return ImageOps.fit(image, (size, size), method=Image.BILINEAR, centering=(0.5, 0.5))

    def _group_info(self, group, members):
        """Dish info for a merged group, combined from its members' rows."""
        rows = [self.dish_info[m] for m in members if m in self.dish_info]
        base = dict(rows[0]) if rows else {}
        diets = {r.get("diet") for r in rows}
        tags = lambda key: ", ".join(sorted({t for r in rows for t in self.split_tags(r.get(key))}))
        base.update({"class": group, "display_name": group.replace("_", " ").title(),
                     "diet": diets.pop() if len(diets) == 1 else "either",
                     "contains": tags("contains") or None, "may_contain": tags("may_contain") or None})
        codes = {r.get("source_code") for r in rows}
        if len(codes) != 1:            # members use different nutrition entries -> don't pick one
            base.update({"match": "none", "note": "the merged types have different nutrition values"})
        else:
            names = ", ".join(self.display_name_raw(m) for m in members)
            base["note"] = f"{base.get('note') or ''}; covers {names}".strip("; ")
        return base

    @staticmethod
    def display_name_raw(class_name):
        return class_name.replace("_", " ").title()

    def predict(self, image: Image.Image) -> Prediction:
        raw = self.model.predict(self.preprocess(image), verbose=0)[0]
        probs = np.array([raw[cols].sum() for cols in self.output_columns])
        order = np.argsort(probs)[::-1]
        names = self.output_names
        top = [(names[i], float(probs[i])) for i in order[:3]]
        best, confidence = top[0]

        # Low confidence -> "not sure", whatever the top class is (also for not_food / other_food)
        if confidence < self.threshold:
            suggestions = [names[i] for i in order
                           if names[i] not in REJECT_CLASSES and probs[i] >= self.suggestion_min][:3]
            return Prediction("unsure", top, confidence=confidence, suggestions=suggestions)
        if best == NOT_FOOD:
            return Prediction("not_food", top, confidence=confidence)
        if best == OTHER_FOOD:
            return Prediction("other_food", top, confidence=confidence)
        return Prediction("dish", top, dish=best, confidence=confidence)

    # ---------- dish information ----------
    def display_name(self, class_name: str) -> str:
        if class_name == NOT_FOOD:
            return "Not food"
        if class_name == OTHER_FOOD:
            return "Other food"
        info = self.dish_info.get(class_name)
        return info["display_name"] if info and info.get("display_name") else self.display_name_raw(class_name)

    def info(self, class_name: str) -> dict | None:
        return self.dish_info.get(class_name)

    @staticmethod
    def has_nutrition(info: dict) -> bool:
        return bool(info and info.get("match") != "none" and info.get("kcal_100g") is not None
                    and str(info.get("per100_check", "")).startswith("ok"))

    @staticmethod
    def has_serving(info: dict) -> bool:
        return bool(ThaliScan.has_nutrition(info) and info.get("serving_g") is not None
                    and str(info.get("serving_check", "")).startswith("ok"))

    @staticmethod
    def nutrition_rows(info: dict, grams: float) -> list:
        """Nutrients for `grams` of food, scaled from the per-100 g values."""
        factor = grams / 100.0
        rows = []
        for label, key, unit in (("Energy", "kcal_100g", "kcal"), ("Protein", "protein_100g", "g"),
                                 ("Carbohydrates", "carbs_100g", "g"), ("Fat", "fat_100g", "g"),
                                 ("Fibre", "fibre_100g", "g")):
            value = info.get(key)
            if value is None:
                rows.append((label, "not available"))
            else:
                amount = float(value) * factor
                rows.append((label, f"{amount:.0f} {unit}" if unit == "kcal" else f"{amount:.1f} {unit}"))
        return rows

    @staticmethod
    def split_tags(text):
        return [t.strip() for t in str(text).split(",") if t.strip()] if text else []
