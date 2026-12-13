"""ThaliScan - Streamlit app: 3D home page + scanner (light / dark).

Run locally from the ThaliScan project folder:
    .venv/bin/python -m streamlit run app.py
"""
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, UnidentifiedImageError

from thaliscan_core import ThaliScan, MODEL_PATH, DISH_INFO_PATH

HERO_3D_PATH = Path(__file__).resolve().parent / "hero3d.html"

st.set_page_config(page_title="ThaliScan", page_icon="🥗", layout="centered")

DIET = {
    "veg": ("#2e9e4f", "Veg"),
    "non-veg": ("#d64532", "Non-veg"),
    "egg": ("#e58a1f", "Egg"),
    "either": ("#8a6d3b", "Veg or non-veg"),
}
MACRO_COLORS = {"Protein": "#5aa9e6", "Carbs": "#f2b134", "Fat": "#e8573f"}

# ------------------------------------------------------------------ style
THEMES = {
    "light": {
        "bg": "#f4f8ef", "glow1": "#dcefc8", "glow2": "#fde7d3", "card": "#ffffff", "text": "#1f2a1f",
        "muted": "#8a9781", "soft": "#f1f7ea", "soft_text": "#2b4a2f", "soft_border": "#d9e6cf", "strip": "#f6f9f2",
        "track": "#eef2ea", "accent": "#3d8b4f", "accent_soft": "#e8f3dd", "dark_btn": "#1f2a1f", "dark_btn_text": "#ffffff",
        "warn_bg": "#fff1e6", "warn_text": "#b5541b", "grey_bg": "#f5f5f2", "grey_text": "#6b6b63",
        "plate_ring": "#f4f1ea", "shadow": "rgba(61,96,40,0.10)", "plate_shadow": "rgba(31,42,31,0.25)",
        "input_bg": "#f6f9f2", "border": "#e2eadb", "cta_bg": "#3d8b4f", "cta_text": "#ffffff", "gold": "#e8962a",
    },
    "dark": {
        "bg": "#0f1511", "glow1": "#1d3324", "glow2": "#33261c", "card": "#18211b", "text": "#eef3ea",
        "muted": "#93a38b", "soft": "#223026", "soft_text": "#cfe6c4", "soft_border": "#2f4234", "strip": "#1f2a22",
        "track": "#2a362d", "accent": "#6cc283", "accent_soft": "#243a2a", "dark_btn": "#6cc283", "dark_btn_text": "#0f1511",
        "warn_bg": "#3a2618", "warn_text": "#f2a571", "grey_bg": "#252b27", "grey_text": "#b5bdb0",
        "plate_ring": "#253028", "shadow": "rgba(0,0,0,0.45)", "plate_shadow": "rgba(0,0,0,0.6)",
        "input_bg": "#1f2a22", "border": "#2f3b32", "cta_bg": "#6cc283", "cta_text": "#0f1511", "gold": "#f2b134",
    },
}


def theme_css(t, page):
    width = 1120 if page == "home" else 720
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea {{font-family: 'Plus Jakarta Sans', sans-serif !important;}}
.stApp {{background: radial-gradient(1200px 600px at 10% -10%, {t['glow1']} 0%, transparent 60%),
                    radial-gradient(900px 500px at 110% 10%, {t['glow2']} 0%, transparent 55%), {t['bg']};
        color: {t['text']};}}
/* no Streamlit top bar (Share / star / edit / GitHub), no footer */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], #MainMenu, footer {{display: none !important;}}
.block-container {{max-width: {width}px; padding-top: 1.4rem; padding-bottom: 4rem;}}
.stApp p, .stApp li, .stApp label, .stMarkdown, [data-testid="stWidgetLabel"] {{color: {t['text']};}}

.ts-title {{font-size: 2.1rem; font-weight: 800; color: {t['text']}; letter-spacing: -0.6px; line-height: 1.15; margin: 0.3rem 0 1.1rem;}}
.ts-title span {{color: {t['accent']};}}

/* cards: st.container(key="card_...") */
[class*="st-key-card_"] {{background: {t['card']}; border-radius: 26px; box-shadow: 0 10px 30px {t['shadow']};
    padding: 1.1rem 1.2rem 1.2rem; margin-bottom: 0.4rem;}}

/* Streamlit widgets follow the chosen theme */
[data-testid="stFileUploaderDropzone"], [data-testid="stFileUploader"] section {{background: {t['input_bg']} !important;
    border-color: {t['border']} !important; color: {t['text']} !important;}}
[data-testid="stFileUploader"] *, [data-testid="stCameraInput"] * {{color: {t['text']};}}
[data-testid="stFileUploaderFile"], [data-testid="stFileChip"] {{background: {t['soft']} !important;}}
[data-testid="stCameraInput"] > div {{background: {t['input_bg']}; border-color: {t['border']};}}
[data-testid="stFileUploaderDropzone"] {{border: 2px dashed {t['soft_border']} !important; border-radius: 20px !important;
    padding: 1.2rem 1.1rem !important; transition: border-color .2s, background .2s;}}
[data-testid="stFileUploaderDropzone"]:hover {{border-color: {t['accent']} !important; background: {t['accent_soft']} !important;}}
[data-testid="stFileUploaderDropzoneInstructions"] svg {{color: {t['accent']} !important; fill: {t['accent']} !important;}}
[data-testid="stFileUploaderDropzoneInstructions"] small, [data-testid="stFileUploaderDropzoneInstructions"] span + small
    {{color: {t['muted']} !important;}}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"], [data-testid="stCameraInputButton"] {{
    background: {t['dark_btn']} !important; color: {t['dark_btn_text']} !important; border: none !important;
    border-radius: 999px !important; font-weight: 700 !important; padding: 0.45rem 1.25rem !important; opacity: 1 !important;}}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"] *, [data-testid="stCameraInputButton"] * {{
    color: {t['dark_btn_text']} !important; fill: {t['dark_btn_text']} !important;}}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"]:hover, [data-testid="stCameraInputButton"]:hover {{
    background: {t['accent']} !important;}}
[data-testid="stFileChipDeleteBtn"] button, [data-testid="stFileChips"] button[kind="borderlessIcon"] {{
    background: transparent !important; color: {t['muted']} !important; border-radius: 999px !important;}}
[data-testid="stFileChipDeleteBtn"] button:hover, [data-testid="stFileChips"] button[kind="borderlessIcon"]:hover {{
    background: {t['accent_soft']} !important; color: {t['accent']} !important;}}
[data-testid="stFileChipDeleteBtn"] button *, [data-testid="stFileChips"] button[kind="borderlessIcon"] * {{
    color: inherit !important;}}
div[data-baseweb="select"] > div {{background: {t['input_bg']} !important; border-color: {t['border']} !important;
    color: {t['text']} !important;}}
div[data-baseweb="select"] input, div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{color: {t['text']} !important;
    fill: {t['text']} !important;}}
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li, div[data-baseweb="menu"] {{background: {t['card']} !important;
    color: {t['text']} !important;}}
div[data-baseweb="popover"] li:hover {{background: {t['soft']} !important;}}
[data-testid="stPopoverBody"] {{background: {t['card']} !important; border: 1px solid {t['border']} !important;}}
[data-testid="stExpander"] details {{background: {t['card']}; border-color: {t['border']}; border-radius: 18px;}}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{color: {t['text']} !important;}}
[data-testid="stToast"] {{background: {t['card']} !important; color: {t['text']} !important;}}
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stSliderThumbValue"] {{color: {t['muted']} !important;}}
[data-testid="stSpinner"] * {{color: {t['text']} !important;}}
[data-testid="stAlert"] {{background: {t['soft']} !important; color: {t['text']} !important;}}
[data-testid="stButtonGroup"] button {{background: {t['soft']}; color: {t['soft_text']}; border-color: {t['soft_border']};
    border-radius: 999px !important;}}
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind*="Active"] {{
    background: {t['accent_soft']}; color: {t['accent']}; border-color: {t['accent']};}}

/* buttons */
.stButton > button, [data-testid="stPopover"] button {{border-radius: 999px; border: 1px solid {t['soft_border']};
    background: {t['soft']}; color: {t['soft_text']}; font-weight: 600; padding: 0.35rem 1rem;}}
.stButton > button:hover, [data-testid="stPopover"] button:hover {{border-color: {t['accent']}; color: {t['accent']};
    background: {t['accent_soft']};}}
.st-key-add_today button {{background: {t['dark_btn']}; color: {t['dark_btn_text']}; border: none; padding: 0.7rem 1.4rem;
    font-size: 1rem;}}
.st-key-add_today button:hover {{background: {t['accent']}; color: {t['dark_btn_text']};}}
.st-key-minus button, .st-key-plus button {{width: 46px; height: 46px; padding: 0; font-size: 1.4rem;
    background: {t['dark_btn']}; color: {t['dark_btn_text']}; border: none;}}
.st-key-minus button:hover, .st-key-plus button:hover {{background: {t['accent']}; color: {t['dark_btn_text']};}}
.st-key-theme_toggle {{align-items: flex-end;}}
.stButton > button p, .stButton > button span, [data-testid="stPopover"] button p {{color: inherit !important;}}
.st-key-minus button p, .st-key-plus button p {{font-size: 1.6rem !important; line-height: 1 !important; font-weight: 600;}}

/* portion stepper stays on one row, also on phones */
.st-key-stepper [data-testid="stHorizontalBlock"] {{flex-wrap: nowrap !important; align-items: center;}}
.st-key-stepper [data-testid="stColumn"] {{min-width: 0 !important; width: auto !important; flex: 0 0 auto !important;}}
.st-key-stepper [data-testid="stColumn"]:nth-child(2) {{flex: 1 1 auto !important;}}
.st-key-pick_other {{align-items: center;}}

/* hero */
.ts-plate {{width: 210px; height: 210px; border-radius: 50%; overflow: hidden; margin: 0.6rem auto 0.4rem;
    box-shadow: 0 18px 36px {t['plate_shadow']}, 0 0 0 10px {t['plate_ring']};}}
.ts-plate img {{width: 100%; height: 100%; object-fit: cover;}}
.ts-kicker {{text-align: center; color: {t['muted']}; font-weight: 700; font-size: 0.78rem; letter-spacing: 1.5px;
    text-transform: uppercase; margin-top: 0.9rem;}}
.ts-dish {{text-align: center; font-size: 2rem; font-weight: 800; color: {t['text']}; letter-spacing: -0.5px; margin: 0.1rem 0 0.4rem;}}
.ts-chips {{text-align: center; margin-bottom: 0.4rem;}}
.ts-chip {{display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.25rem 0.75rem; border-radius: 999px;
    font-size: 0.82rem; font-weight: 600; margin: 0.15rem; background: {t['soft']}; color: {t['soft_text']};}}
.ts-chip.warn {{background: {t['warn_bg']}; color: {t['warn_text']};}}
.ts-chip.soft {{background: {t['grey_bg']}; color: {t['grey_text']}; font-weight: 500;}}
.ts-dot {{width: 10px; height: 10px; border-radius: 2px; border: 2px solid currentColor; display: inline-flex;
    align-items: center; justify-content: center;}}
.ts-dot::after {{content: ""; width: 4px; height: 4px; border-radius: 50%; background: currentColor;}}

/* macro strip */
.ts-strip {{display: flex; align-items: flex-end; justify-content: space-between; background: {t['strip']}; border-radius: 20px;
    padding: 0.9rem 1.1rem; margin: 0.4rem 0;}}
.ts-strip .lbl {{font-size: 0.72rem; color: {t['muted']}; letter-spacing: 1px; text-transform: uppercase;}}
.ts-strip .big {{font-size: 1.9rem; font-weight: 800; color: {t['text']}; line-height: 1.1;}}
.ts-strip .val {{font-size: 1.05rem; font-weight: 700; color: {t['text']}; opacity: 0.85;}}
.ts-portion {{text-align: center; font-weight: 700; font-size: 1.05rem; color: {t['text']}; padding-top: 0.55rem;}}
.ts-portion small {{display: block; font-weight: 500; color: {t['muted']}; font-size: 0.78rem;}}
.ts-note {{color: {t['muted']}; font-size: 0.8rem; line-height: 1.45;}}
.ts-section {{font-weight: 700; color: {t['text']}; font-size: 1.02rem; margin: 0.2rem 0 0.4rem;}}
.ts-bar {{height: 8px; border-radius: 4px; background: {t['track']}; overflow: hidden; margin: 0.2rem 0 0.6rem;}}
.ts-bar > div {{height: 100%; border-radius: 4px; background: {t['accent']};}}
.ts-row {{display: flex; justify-content: space-between; font-size: 0.9rem; color: {t['text']};}}
.ts-empty {{text-align: center; padding: 1.2rem 0.5rem 0.6rem;}}
.ts-empty .emoji {{font-size: 3rem;}}
.ts-empty h3 {{margin: 0.3rem 0; color: {t['text']};}}
.ts-log {{display: flex; justify-content: space-between; padding: 0.45rem 0; border-bottom: 1px dashed {t['border']};
    font-size: 0.92rem; color: {t['text']};}}

/* nav */
.st-key-nav [data-testid="stHorizontalBlock"] {{flex-wrap: nowrap !important;}}
.st-key-nav [data-testid="stColumn"] {{min-width: 0 !important; width: auto !important; flex: 1 1 auto !important;}}
.st-key-nav [data-testid="stColumn"]:last-child {{flex: 0 0 auto !important;}}
.st-key-go_home button {{background: transparent; border-color: {t['border']}; padding: 0.3rem 0.95rem;}}

/* ---------------- home ---------------- */
@keyframes tsUp {{from {{opacity: 0; transform: translateY(18px);}} to {{opacity: 1; transform: none;}}}}
@keyframes tsPulse {{0% {{box-shadow: 0 0 0 0 {t['accent']}88;}} 70% {{box-shadow: 0 0 0 9px {t['accent']}00;}}
    100% {{box-shadow: 0 0 0 0 {t['accent']}00;}}}}
@keyframes tsScroll {{to {{transform: translateX(-50%);}}}}
.ts-up {{animation: tsUp .8s cubic-bezier(.2,.7,.2,1) both;}}
.ts-eyebrow {{display: inline-flex; align-items: center; gap: 0.55rem; padding: 0.35rem 0.9rem; border-radius: 999px;
    background: {t['accent_soft']}; color: {t['accent']}; border: 1px solid {t['soft_border']}; font-weight: 700; font-size: 0.8rem;}}
.ts-eyebrow i {{width: 8px; height: 8px; border-radius: 50%; background: {t['accent']}; animation: tsPulse 2s infinite;}}
.ts-h1 {{font-size: clamp(2.4rem, 5.2vw, 3.6rem); font-weight: 800; letter-spacing: -1.8px; line-height: 1.03;
    color: {t['text']}; margin: 1rem 0 0.9rem;}}
.ts-h1 span {{background: linear-gradient(110deg, {t['accent']} 10%, {t['gold']} 95%); -webkit-background-clip: text;
    background-clip: text; color: transparent;}}
.ts-sub {{font-size: 1.07rem; line-height: 1.6; color: {t['muted']}; max-width: 31rem; margin-bottom: 1.3rem;}}
.ts-sub b {{color: {t['text']}; font-weight: 700;}}
.ts-ticks {{display: flex; flex-wrap: wrap; gap: 0.4rem 1.1rem; color: {t['muted']}; font-size: 0.86rem; font-weight: 600;
    margin-top: 0.9rem;}}
.ts-ticks span::before {{content: "✓"; color: {t['accent']}; font-weight: 800; margin-right: 0.35rem;}}
.st-key-cta_start button, .st-key-cta_band button {{background: {t['cta_bg']} !important; color: {t['cta_text']} !important;
    border: none !important; padding: 0.8rem 1.9rem !important; font-size: 1.05rem; font-weight: 800;
    box-shadow: 0 14px 30px {t['accent']}55; transition: transform .15s ease, box-shadow .15s ease;}}
.st-key-cta_start button:hover, .st-key-cta_band button:hover {{transform: translateY(-2px);
    box-shadow: 0 18px 36px {t['accent']}77; color: {t['cta_text']} !important;}}
.st-key-cta_start button p, .st-key-cta_band button p {{font-size: 1.05rem !important; font-weight: 800 !important;}}
.st-key-hero iframe {{border-radius: 28px;}}

.ts-stats {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.8rem; margin: 1.2rem 0 0.6rem;}}
.ts-stat {{background: {t['card']}; border: 1px solid {t['border']}; border-radius: 22px; padding: 1.05rem 1.1rem;
    box-shadow: 0 10px 26px {t['shadow']};}}
.ts-stat b {{display: block; font-size: 1.95rem; font-weight: 800; letter-spacing: -1px; color: {t['text']};}}
.ts-stat b em {{font-style: normal; color: {t['accent']};}}
.ts-stat span {{font-size: 0.82rem; color: {t['muted']}; line-height: 1.35; display: block;}}

.ts-marquee {{overflow: hidden; margin: 0.35rem 0; -webkit-mask-image: linear-gradient(90deg, transparent, #000 8%, #000 92%, transparent);
    mask-image: linear-gradient(90deg, transparent, #000 8%, #000 92%, transparent);}}
.ts-track {{display: flex; gap: 0.6rem; width: max-content; animation: tsScroll 55s linear infinite;}}
.ts-track.rev {{animation-direction: reverse; animation-duration: 65s;}}
.ts-marquee:hover .ts-track {{animation-play-state: paused;}}
.ts-mchip {{display: inline-flex; align-items: center; gap: 0.5rem; white-space: nowrap; padding: 0.5rem 1rem; border-radius: 999px;
    background: {t['card']}; border: 1px solid {t['border']}; color: {t['text']}; font-weight: 600; font-size: 0.92rem;}}

.ts-k {{color: {t['accent']}; font-weight: 800; font-size: 0.74rem; letter-spacing: 1.8px; text-transform: uppercase;
    margin-top: 2.8rem;}}
.ts-h2 {{font-size: clamp(1.6rem, 3vw, 2.1rem); font-weight: 800; letter-spacing: -0.8px; color: {t['text']};
    margin: 0.3rem 0 1.1rem; line-height: 1.15;}}
.ts-grid3 {{display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem;}}
.ts-step, .ts-feat {{background: {t['card']}; border: 1px solid {t['border']}; border-radius: 24px; padding: 1.25rem 1.2rem;
    box-shadow: 0 10px 26px {t['shadow']}; transition: transform .2s ease, border-color .2s ease;}}
.ts-step:hover, .ts-feat:hover {{transform: translateY(-4px); border-color: {t['accent']};}}
.ts-step .num {{width: 42px; height: 42px; border-radius: 14px; display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 1.1rem; color: {t['cta_text']}; background: linear-gradient(135deg, {t['accent']}, {t['gold']});
    margin-bottom: 0.8rem;}}
.ts-feat .ico {{width: 46px; height: 46px; border-radius: 15px; display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; background: {t['accent_soft']}; margin-bottom: 0.75rem;}}
.ts-step h4, .ts-feat h4 {{margin: 0 0 0.3rem; font-size: 1.04rem; font-weight: 800; color: {t['text']}; padding: 0;}}
.ts-step p, .ts-feat p {{margin: 0; font-size: 0.9rem; line-height: 1.5; color: {t['muted']} !important;}}

.st-key-band {{margin-top: 2.8rem; border-radius: 30px; padding: 2.2rem 1.6rem 1.8rem; text-align: center;
    background: radial-gradient(600px 220px at 15% 0%, {t['accent']}44, transparent 70%),
                radial-gradient(500px 220px at 90% 100%, {t['gold']}40, transparent 70%), {t['card']};
    border: 1px solid {t['border']}; box-shadow: 0 16px 40px {t['shadow']}; align-items: center;}}
.ts-band-h, .ts-band-p {{text-align: center;}}
.ts-band-h {{font-size: clamp(1.5rem, 3vw, 2rem); font-weight: 800; letter-spacing: -0.8px; color: {t['text']}; margin: 0;}}
.ts-band-p {{color: {t['muted']}; margin: 0.4rem 0 0.4rem;}}
.ts-foot {{text-align: center; color: {t['muted']}; font-size: 0.78rem; margin-top: 1.6rem; line-height: 1.6;}}

@media (max-width: 760px) {{
  .st-key-hero iframe {{height: 380px !important;}}
  .ts-stats {{grid-template-columns: repeat(2, 1fr);}}
  .ts-grid3 {{grid-template-columns: 1fr;}}
  .ts-h1 {{letter-spacing: -1.2px;}}
}}
</style>
"""


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Warming up the ThaliScan model ...")
def load_scanner():
    return ThaliScan()


def plate_html(image):
    buf = BytesIO()
    image.save(buf, "JPEG", quality=88)
    data = base64.b64encode(buf.getvalue()).decode()
    return f"<div class='ts-plate'><img src='data:image/jpeg;base64,{data}'></div>"


def ring_svg(parts, center_top, center_bottom, size=150, stroke=16):
    """Donut chart. parts = [(value, colour), ...]. Uses the active theme T for track and text."""
    r = (size - stroke) / 2
    circ = 2 * 3.14159 * r
    total = sum(v for v, _ in parts) or 1
    offset, arcs = 0.0, ""
    for value, color in parts:
        length = circ * value / total
        if length > 0:
            arcs += (f"<circle cx='{size/2}' cy='{size/2}' r='{r}' fill='none' stroke='{color}' stroke-width='{stroke}' "
                     f"stroke-dasharray='{length:.2f} {circ - length:.2f}' stroke-dashoffset='{-offset:.2f}' "
                     f"stroke-linecap='butt' transform='rotate(-90 {size/2} {size/2})'/>")
        offset += length
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 {size} {size}'>"
            f"<circle cx='{size/2}' cy='{size/2}' r='{r}' fill='none' stroke='{T['track']}' stroke-width='{stroke}'/>{arcs}"
            f"<text x='50%' y='47%' text-anchor='middle' font-size='22' font-weight='800' fill='{T['text']}' "
            f"font-family='Plus Jakarta Sans, sans-serif'>{center_top}</text>"
            f"<text x='50%' y='62%' text-anchor='middle' font-size='11' fill='{T['muted']}' "
            f"font-family='Plus Jakarta Sans, sans-serif'>{center_bottom}</text></svg>")


def amounts(info, grams):
    f = grams / 100.0
    val = lambda k: None if info.get(k) is None else float(info[k]) * f
    return {"kcal": val("kcal_100g"), "Protein": val("protein_100g"), "Carbs": val("carbs_100g"),
            "Fat": val("fat_100g"), "Fibre": val("fibre_100g")}


def fmt(v, unit="g"):
    return "–" if v is None else (f"{v:.0f}" if unit == "kcal" else f"{v:.1f}{unit}")


@st.cache_data(show_spinner=False)
def dish_table():
    """class -> row of app_data/dish_info.csv. Read without loading TensorFlow, so the home page is instant."""
    df = pd.read_csv(DISH_INFO_PATH)
    return {r["class"]: {k: (None if pd.isna(v) else v) for k, v in r.items()} for _, r in df.iterrows()}


def kcal_label(info):
    """Same numbers the scanner shows: per serving when the serving size is reliable, else per 100 g."""
    if ThaliScan.has_serving(info):
        unit = info.get("serving_unit") or "serving"
        return f"{float(info['kcal_100g']) * float(info['serving_g']) / 100:.0f} kcal / {unit}"
    if ThaliScan.has_nutrition(info):
        return f"{float(info['kcal_100g']):.0f} kcal / 100 g"
    return None


def go(page):
    ss.page = page
    ss.jump = True                  # scroll back to the top after switching


def scroll_to_top():
    if not ss.pop("jump", False):
        return
    ss.jump_n = ss.get("jump_n", 0) + 1
    components.html(f"""<script>/* {ss.jump_n} */
      const d = window.parent.document;
      d.querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"], .main').forEach(e => e.scrollTo(0, 0));
      window.parent.scrollTo(0, 0);</script>""", height=0)


# ------------------------------------------------------------------ state
ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("log", [])
ss.setdefault("goal", 2000)
ss.setdefault("image_key", None)
ss.setdefault("override", None)
ss.setdefault("portion", None)
if "dark" not in ss:            # start from the browser / phone setting
    try:
        ss.dark = (st.context.theme.type == "dark")
    except Exception:  # noqa: BLE001
        ss.dark = False

# ------------------------------------------------------------------ nav (both pages)
nav_l, nav_r = st.container(key="nav").columns([4, 1.3], vertical_alignment="center")
with nav_r:
    with st.container(key="theme_toggle"):
        st.toggle("🌙 Dark", key="dark")
T = THEMES["dark" if ss.dark else "light"]
st.markdown(theme_css(T, ss.page), unsafe_allow_html=True)
scroll_to_top()


# ------------------------------------------------------------------ home page
def hero_scene():
    """The interactive 3D thali (three.js). Hover data comes from the same nutrition table the scanner uses."""
    table = dish_table()
    data = {}
    for key in ("biryani", "chapati", "chana_masala", "palak_paneer", "paneer_masala", "gulab_jamun", "samosa",
                "masala_papad"):
        info = table.get(key, {})
        data[key] = {"name": info.get("display_name") or key.replace("_", " ").title(), "diet": info.get("diet"),
                     "kcal": kcal_label(info), "sub": "Scan a photo for macros + allergens"}
    data["thali"] = {"name": "Steel thali", "diet": None, "kcal": None,
                     "sub": "Whole thalis are one of the 38 dishes ThaliScan knows."}
    theme = {"dark": ss.dark, "accent": T["accent"], "text": T["text"], "muted": T["muted"], "card": T["card"],
             "border": T["border"]}
    html = HERO_3D_PATH.read_text(encoding="utf-8")
    return html.replace("/*__DATA__*/null", json.dumps(data)).replace("/*__THEME__*/null", json.dumps(theme))


def home_page():
    table = dish_table()
    with st.container(key="hero"):
        left, right = st.columns([1, 1.12], vertical_alignment="center", gap="large")
        with left:
            st.markdown(
                "<div class='ts-up'><span class='ts-eyebrow'><i></i>CNN trained from scratch · 38 Indian dishes</span>"
                "<div class='ts-h1'>Snap your plate.<br><span>Know your food.</span></div>"
                "<div class='ts-sub'><b>ThaliScan</b> names the dish from one photo, flags veg or non-veg and common "
                "allergens, and estimates calories for the portion you actually ate.</div></div>",
                unsafe_allow_html=True)
            st.button("Start scanning  →", key="cta_start", on_click=go, args=("scan",))
            st.markdown("<div class='ts-ticks ts-up' style='animation-delay:.25s'><span>Camera or upload</span>"
                        "<span>Free</span><span>Photos aren't saved</span></div>", unsafe_allow_html=True)
        with right:
            if HERO_3D_PATH.exists():
                components.html(hero_scene(), height=470)
            else:
                st.markdown("<div style='font-size:9rem;text-align:center'>🍛</div>", unsafe_allow_html=True)

    st.markdown(
        "<div class='ts-stats ts-up' style='animation-delay:.35s'>"
        "<div class='ts-stat'><b>38</b><span>Indian dishes learned, plus 'not food' and 'other food'</span></div>"
        "<div class='ts-stat'><b>80.7<em>%</em></b><span>right on the first guess, on unseen test photos</span></div>"
        "<div class='ts-stat'><b>90.8<em>%</em></b><span>precise when it's confident enough to name a dish</span></div>"
        "<div class='ts-stat'><b>26.6<em>k</em></b><span>training photos, no pretrained weights</span></div>"
        "</div>", unsafe_allow_html=True)

    # dish marquee (pizzas are shown as one, like in the scanner)
    names, seen = [], set()
    for cls, info in table.items():
        name, diet = (("Pizza", "either") if cls.endswith("_pizza") else (info.get("display_name"), info.get("diet")))
        if name and name not in seen:
            seen.add(name)
            names.append((name, diet))
    names.sort()
    dot = {"veg": "#2e9e4f", "non-veg": "#d64532", "egg": "#e58a1f", "either": "#a07a3f"}

    def chips(items):
        one = "".join(f"<span class='ts-mchip'><span class='ts-dot' style='color:{dot.get(d, '#8a9781')}'></span>{n}"
                      f"</span>" for n, d in items)
        return one + one                     # doubled for a seamless loop

    half = len(names) // 2
    st.markdown("<div class='ts-k'>The menu</div><div class='ts-h2'>From aloo gobi to vada pav</div>"
                f"<div class='ts-marquee'><div class='ts-track'>{chips(names[:half])}</div></div>"
                f"<div class='ts-marquee'><div class='ts-track rev'>{chips(names[half:])}</div></div>",
                unsafe_allow_html=True)

    st.markdown(
        "<div class='ts-k'>How it works</div><div class='ts-h2'>From photo to facts in one tap</div>"
        "<div class='ts-grid3'>"
        "<div class='ts-step'><div class='num'>1</div><h4>Snap or upload</h4>"
        "<p>One dish, close up, in good light. The camera works right in your phone's browser.</p></div>"
        "<div class='ts-step'><div class='num'>2</div><h4>The CNN takes a look</h4>"
        "<p>A five-block convolutional network, trained from scratch on the Khana dataset, reads a 128 px "
        "centre crop.</p></div>"
        "<div class='ts-step'><div class='num'>3</div><h4>Get the facts</h4>"
        "<p>Dish name, veg / non-veg, allergens and calories for your portion, from INDB and UK CoFID.</p></div>"
        "</div>", unsafe_allow_html=True)

    feats = [("🟢", "Veg / non-veg marker", "The familiar square-dot symbol, right under the dish name."),
             ("⚠️", "Allergen heads-up", "Dairy, gluten, nuts and more, based on a typical recipe."),
             ("🔥", "Calories per portion", "Tap − / + to match your serving. Macros update live."),
             ("📊", "Daily calorie ring", "Add dishes to today and watch the ring fill toward your goal."),
             ("🤔", "Knows when it doesn't know", "Non-food and unfamiliar dishes are flagged, not guessed."),
             ("👆", "One-tap correction", "Wrong guess? Pick the right dish and the numbers follow.")]
    st.markdown("<div class='ts-k'>Features</div><div class='ts-h2'>More than a name tag</div><div class='ts-grid3'>"
                + "".join(f"<div class='ts-feat'><div class='ico'>{i}</div><h4>{h}</h4><p>{p}</p></div>"
                          for i, h, p in feats) + "</div>", unsafe_allow_html=True)

    with st.container(key="band"):
        st.markdown("<div class='ts-band-h'>Hungry? Point your camera at a plate.</div>"
                    "<div class='ts-band-p'>Works best with one dish per photo.</div>", unsafe_allow_html=True)
        st.button("Start scanning  →", key="cta_band", on_click=go, args=("scan",))

    st.markdown("<div class='ts-foot'>Nutrition: Indian Nutrient Databank (INDB 2024.11) and UK CoFID 2021 · "
                "estimates, not dietary advice · predictions can be wrong</div>", unsafe_allow_html=True)


if ss.page == "home":
    home_page()
    st.stop()

# ------------------------------------------------------------------ scanner page
with nav_l:
    st.button("←  Home", key="go_home", on_click=go, args=("home",))
st.markdown("<div class='ts-title'>What's on your <span>plate</span> today?</div>", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("The trained model is missing: models/thaliscan_cnn.keras. Run train.py first.")
    st.stop()
try:
    scanner = load_scanner()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the model: {exc}")
    st.stop()

# ------------------------------------------------------------------ input card
with st.container(key="card_input"):
    mode = st.segmented_control("Input", ["📷  Camera", "🖼️  Upload"], default="🖼️  Upload",
                                label_visibility="collapsed", key="mode")
    if mode == "📷  Camera":
        source = st.camera_input("Snap one dish", label_visibility="collapsed")
    else:
        source = st.file_uploader("Photo of one dish", type=["jpg", "jpeg", "png", "webp"],
                                  label_visibility="collapsed")
    st.markdown("<span class='ts-note'>One dish per photo, close up, in good light.</span>", unsafe_allow_html=True)


def today_card():
    if not ss.log:
        return
    with st.container(key="card_today"):
        total = sum(item["kcal"] or 0 for item in ss.log)
        c1, c2 = st.columns([1, 1.4], vertical_alignment="center")
        with c1:
            left = max(ss.goal - total, 0)
            st.markdown(ring_svg([(total, T["accent"]), (left, T["track"])], f"{total:.0f}",
                                 f"of {ss.goal} kcal"), unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='ts-section'>Today</div>", unsafe_allow_html=True)
            for i, item in enumerate(ss.log):
                kcal = "kcal n/a" if item["kcal"] is None else f"{item['kcal']:.0f} kcal"
                st.markdown(f"<div class='ts-log'><span>{item['name']}</span><span>{kcal}</span></div>",
                            unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            if b1.button("Undo last", key="undo", width="stretch"):
                ss.log.pop()
                st.rerun()
            if b2.button("Clear day", key="clear", width="stretch"):
                ss.log = []
                st.rerun()
        ss.goal = st.slider("Daily goal (kcal)", 1200, 3500, ss.goal, 50, key="goal_slider")
        st.markdown("<span class='ts-note'>Today's list lives in this browser tab only and resets when you "
                    "reload.</span>", unsafe_allow_html=True)


if source is None:
    today_card()
    st.stop()

raw = source.getvalue()
key = hashlib.sha1(raw).hexdigest()
if key != ss.image_key:                     # new photo -> reset choices
    ss.image_key, ss.override, ss.portion = key, None, None

try:
    image = Image.open(BytesIO(raw))
    image.load()
except (UnidentifiedImageError, OSError):
    st.error("That file could not be read as an image. Please try a JPG or PNG photo.")
    st.stop()

with st.spinner("Looking at your food ..."):
    result = scanner.predict(image)

dish = ss.override or (result.dish if result.kind == "dish" else None)

# ------------------------------------------------------------------ result card
with st.container(key="card_result"):
    st.markdown(plate_html(scanner.model_view(image, 420)), unsafe_allow_html=True)

    if dish:
        info = scanner.info(dish) or {}
        kicker = "You picked" if ss.override else "Looks like"
        st.markdown(f"<div class='ts-kicker'>{kicker}</div><div class='ts-dish'>{scanner.display_name(dish)}</div>",
                    unsafe_allow_html=True)
        color, label = DIET.get(info.get("diet"), ("#8a9781", "Diet unknown"))
        chips = f"<span class='ts-chip' style='color:{color}'><span class='ts-dot'></span>{label}</span>"
        if not ss.override:
            chips += f"<span class='ts-chip soft'>{result.confidence * 100:.0f}% sure</span>"
        chips += "".join(f"<span class='ts-chip warn'>{t}</span>" for t in scanner.split_tags(info.get("contains")))
        chips += "".join(f"<span class='ts-chip soft'>may have {t}</span>"
                         for t in scanner.split_tags(info.get("may_contain")))
        st.markdown(f"<div class='ts-chips'>{chips}</div>", unsafe_allow_html=True)
    else:
        if result.kind == "not_food":
            emoji, head, text = "🙈", "That's not food", "ThaliScan only recognises dishes. Try a photo of a plate."
        elif result.kind == "other_food":
            emoji, head, text = "🤔", "Tasty, but new to me", "This dish isn't one ThaliScan has learned yet."
        else:
            emoji, head, text = "🧐", "Not sure", "Try a closer, brighter photo of a single dish."
        st.markdown(f"<div class='ts-empty'><div class='emoji'>{emoji}</div><h3>{head}</h3>"
                    f"<span class='ts-note'>{text}</span></div>", unsafe_allow_html=True)

    # "Not right?" / "Is it one of these?" -> tap to choose
    options = [name for name, p in result.top
               if name not in ("not_food", "other_food") and name != dish and p >= 0.05]
    if result.kind == "unsure":
        options = [s for s in result.suggestions if s != dish] or options
    if options:
        prompt = "Not right? Tap the dish:" if dish else "Is it one of these?"
        st.markdown(f"<div class='ts-note' style='text-align:center;margin-top:0.4rem'>{prompt}</div>",
                    unsafe_allow_html=True)
        cols = st.columns(len(options) + (1 if ss.override else 0))
        for col, name in zip(cols, options):
            prob = dict(result.top).get(name)
            label = scanner.display_name(name) + (f"  ·  {prob * 100:.0f}%" if prob else "")
            if col.button(label, key=f"pick_{name}", width="stretch"):
                ss.override, ss.portion = name, None
                st.rerun()
        if ss.override and cols[-1].button("↺ Model's answer", key="reset_pick", width="stretch"):
            ss.override, ss.portion = None, None
            st.rerun()

    with st.container(key="pick_other"):
        with st.popover("Something else? Choose the dish", width="content"):
            all_dishes = sorted((n for n in scanner.output_names if n not in ("not_food", "other_food")),
                                key=scanner.display_name)
            def apply_choice():
                if ss.get("dish_choice"):
                    ss.override, ss.portion = ss.dish_choice, None
                ss.dish_choice = None          # clear the picker so it doesn't re-apply later

            st.selectbox("Dish", all_dishes, index=None, format_func=scanner.display_name, key="dish_choice",
                         placeholder="Search dishes ...", label_visibility="collapsed", on_change=apply_choice)

# ------------------------------------------------------------------ nutrition card
if dish:
    info = scanner.info(dish) or {}
    with st.container(key="card_nutrition"):
        if scanner.has_nutrition(info):
            if scanner.has_serving(info):
                serving_g = float(info["serving_g"])
                unit = info.get("serving_unit") or "serving"
                step, default, lo, hi = 0.5, 1.0, 0.5, 10.0
            else:
                serving_g, unit = 1.0, "g"
                step, default, lo, hi = 25.0, 100.0, 25.0, 1000.0
            if ss.portion is None:
                ss.portion = default

            stepper = st.container(key="stepper")
            m1, m2, m3 = stepper.columns([1, 5, 1], vertical_alignment="center")
            if m1.button("−", key="minus"):
                ss.portion = max(lo, ss.portion - step)
                st.rerun()
            if m3.button("+", key="plus"):
                ss.portion = min(hi, ss.portion + step)
                st.rerun()
            grams = ss.portion * serving_g
            if unit == "g":
                m2.markdown(f"<div class='ts-portion'>{grams:.0f} g<small>no reliable serving size, so by weight"
                            f"</small></div>", unsafe_allow_html=True)
            else:
                count = f"{ss.portion:g}"
                units = unit if ss.portion == 1 or unit.endswith("s") else unit + "s"
                m2.markdown(f"<div class='ts-portion'>{count} {units}<small>≈ {grams:.0f} g</small></div>",
                            unsafe_allow_html=True)

            a = amounts(info, grams)
            st.markdown(
                "<div class='ts-strip'>"
                f"<div><div class='lbl'>Portion</div><div class='big'>{fmt(a['kcal'], 'kcal')} kcal</div></div>"
                f"<div><div class='lbl'>Fat</div><div class='val'>{fmt(a['Fat'])}</div></div>"
                f"<div><div class='lbl'>Carb</div><div class='val'>{fmt(a['Carbs'])}</div></div>"
                f"<div><div class='lbl'>Prot</div><div class='val'>{fmt(a['Protein'])}</div></div>"
                "</div>", unsafe_allow_html=True)

            c1, c2 = st.columns([1, 1.3], vertical_alignment="center")
            energy = {k: (a[k] or 0) * (9 if k == "Fat" else 4) for k in ("Protein", "Carbs", "Fat")}
            with c1:
                st.markdown(ring_svg([(energy[k], MACRO_COLORS[k]) for k in energy], fmt(a["kcal"], "kcal"), "kcal"),
                            unsafe_allow_html=True)
            with c2:
                total = sum(energy.values()) or 1
                for k in ("Protein", "Carbs", "Fat"):
                    share = 100 * energy[k] / total
                    st.markdown(f"<div class='ts-row'><span>● <b style='color:{MACRO_COLORS[k]}'>{k}</b></span>"
                                f"<span>{share:.0f}% of kcal</span></div>"
                                f"<div class='ts-bar'><div style='width:{share:.1f}%;background:{MACRO_COLORS[k]}'>"
                                f"</div></div>", unsafe_allow_html=True)
                st.markdown(f"<div class='ts-row'><span>Fibre</span><span>{fmt(a['Fibre'])}</span></div>",
                            unsafe_allow_html=True)

            src = f"{info.get('source')} · {info.get('source_name')}"
            if info.get("match") in ("approximate", "partial"):
                src += f" ({info.get('match')} match: {info.get('note')})"
            st.markdown(f"<div class='ts-note'>Estimate from {src}. A photo can't measure portion size and recipes "
                        "differ, so this isn't dietary advice. Allergens are from a typical recipe; if you have an "
                        "allergy, check with whoever made the food.</div>", unsafe_allow_html=True)
            log_kcal = a["kcal"]
        else:
            reason = info.get("note") or "no reliable data in INDB or UK CoFID"
            st.markdown(f"<div class='ts-section'>Nutrition</div><span class='ts-note'>Not available for this dish "
                        f"({reason}). Allergens shown above are from a typical recipe.</span>",
                        unsafe_allow_html=True)
            grams, log_kcal = None, None

        if st.button("＋  Add to today", key="add_today", width="stretch"):
            ss.log.append({"name": scanner.display_name(dish), "kcal": log_kcal})
            st.toast(f"Added {scanner.display_name(dish)}", icon="✅")
            st.rerun()

today_card()
