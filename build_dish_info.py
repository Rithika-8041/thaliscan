"""Build dish_info.csv: nutrition (INDB first, UK CoFID 2021 for gaps) + typical diet/allergen tags.

Usage: python build_dish_info.py <Anuvaad_INDB_2024.11.xlsx> <CoFID 2021 .xlsx> <output.csv>
"""
import csv, sys
import pandas as pd

INDB, COFID, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

# Gaps filled from UK CoFID 2021 (no serving sizes in CoFID -> per 100 g only)
# class -> (CoFID code, match quality, note)
COFID_MATCH = {
 "samosa": ("15-305", "exact", "CoFID 'Samosas, vegetable, retail' (INDB value failed the checks)"),
 "gulab_jamun": ("11-1083", "exact", "CoFID 'Gulab jamen/jambu, retail' (INDB value failed the checks)"),
 "chole_bhature": ("15-108", "partial", "CHOLE ONLY: CoFID Punjabi chick pea curry; no reliable bhatura data in either source"),
 "garlic_bread": ("11-937", "approximate", "CoFID 'Bread, garlic and herb, retail'"),
 "chicken_wings": ("19-541", "approximate", "CoFID 'Chicken wings, marinated, meat and skin, barbecued' (edible part)"),
 "masala_papad": ("11-998", "approximate", "CoFID 'Papadums, takeaway' (plain, without the masala topping)"),
}

# class folder -> (INDB code or None, match quality, note)
MATCH = {
 "aloo_gobi": ("ASC171", "exact", ""),
 "aloo_paratha": ("ASC098", "exact", ""),
 "anda_curry": ("BFP240", "exact", ""),
 "biryani": ("ASC123", "approximate", "INDB has vegetable and mutton biryani, not chicken; vegetable shown, mutton (ASC122) listed below"),
 "chaas": (None, "none", "no buttermilk drink in INDB"),
 "chana_masala": ("ASC162", "approximate", "INDB 'Chickpeas curry (Safed channa curry)'"),
 "chapati": ("ASC096", "exact", ""),
 "chicken_pizza": ("ASC376", "approximate", "INDB only has cheese pizza"),
 "chicken_wings": (None, "none", "no chicken wings in INDB"),
 "chole_bhature": ("ASC143", "approximate", "INDB has bhatura only (no chole)"),
 "dal_khichdi": ("BFP144", "exact", "INDB 'Plain khichdi'"),
 "dhokla": ("ASC474", "exact", ""),
 "falooda": (None, "none", "not in INDB"),
 "fish_curry": ("ASC246", "exact", ""),
 "garlic_bread": (None, "none", "not in INDB"),
 "garlic_naan": ("ASC142", "approximate", "INDB has plain naan"),
 "grilled_sandwich": ("ASC027", "approximate", "INDB 'Cheese and tomato sandwich' (per triangle)"),
 "gulab_jamun": ("ASC348", "exact", ""),
 "hara_bhara_kabab": (None, "none", "not in INDB"),
 "idli": ("ASC144", "exact", ""),
 "jalebi": (None, "none", "not in INDB"),
 "kulfi": ("ASC321", "exact", ""),
 "margherita_pizza": ("ASC376", "approximate", "INDB 'Cheese pizza'"),
 "masala_dosa": ("ASC146", "exact", ""),
 "masala_papad": (None, "none", "not in INDB"),
 "palak_paneer": ("ASC215", "exact", ""),
 "paneer_masala": ("ASC195", "approximate", "INDB 'Paneer curry'"),
 "paneer_pizza": ("ASC376", "approximate", "INDB only has cheese pizza"),
 "papdi_chaat": (None, "none", "INDB has papdi only, not the chaat"),
 "pav_bhaji": ("OSR112", "exact", ""),
 "poha": ("BFP045", "approximate", "INDB 'Vegetable poha'"),
 "rasgulla": ("BFP392", "exact", ""),
 "samosa": ("BFP431", "exact", "INDB 'Vegetable samosa' (potato samosa ASC361 is higher still)"),
 "seekh_kebab": ("BFP199", "exact", "INDB 'Mutton seekh kebab'"),
 "steamed_momo": (None, "none", "not in INDB"),
 "thali": (None, "none", "a thali is a full platter; contents vary too much"),
 "uttapam": ("BFP152", "exact", ""),
 "vada_pav": (None, "none", "not in INDB"),
}

# Typical diet / allergens from standard recipes (NOT from INDB, which has no ingredient lists).
# diet: veg | non-veg | egg | either
TAGS = {
 "aloo_gobi": ("veg", "", "dairy (ghee)"),
 "aloo_paratha": ("veg", "gluten", "dairy (butter/ghee)"),
 "anda_curry": ("egg", "egg", "dairy"),
 "biryani": ("either", "", "dairy (yogurt, ghee), nuts (cashew/almond garnish)"),
 "chaas": ("veg", "dairy", ""),
 "chana_masala": ("veg", "", ""),
 "chapati": ("veg", "gluten", "dairy (ghee)"),
 "chicken_pizza": ("non-veg", "gluten, dairy", ""),
 "chicken_wings": ("non-veg", "", "gluten (coating), soy (sauce), sesame"),
 "chole_bhature": ("veg", "gluten", "dairy (yogurt in dough)"),
 "dal_khichdi": ("veg", "", "dairy (ghee)"),
 "dhokla": ("veg", "", ""),
 "falooda": ("veg", "dairy", "nuts, gluten (vermicelli)"),
 "fish_curry": ("non-veg", "fish", "coconut"),
 "garlic_bread": ("veg", "gluten, dairy", ""),
 "garlic_naan": ("veg", "gluten", "dairy (yogurt/milk, butter)"),
 "grilled_sandwich": ("veg", "gluten", "dairy (butter, cheese)"),
 "gulab_jamun": ("veg", "dairy, gluten", "nuts"),
 "hara_bhara_kabab": ("veg", "", "gluten (breadcrumbs), dairy (paneer)"),
 "idli": ("veg", "", ""),
 "jalebi": ("veg", "gluten", "dairy (ghee)"),
 "kulfi": ("veg", "dairy", "nuts (pistachio, almond)"),
 "margherita_pizza": ("veg", "gluten, dairy", ""),
 "masala_dosa": ("veg", "", "dairy (ghee/butter)"),
 "masala_papad": ("veg", "", ""),
 "palak_paneer": ("veg", "dairy", ""),
 "paneer_masala": ("veg", "dairy", "nuts (cashew paste)"),
 "paneer_pizza": ("veg", "gluten, dairy", ""),
 "papdi_chaat": ("veg", "gluten, dairy", ""),
 "pav_bhaji": ("veg", "gluten, dairy", ""),
 "poha": ("veg", "", "peanuts"),
 "rasgulla": ("veg", "dairy", ""),
 "samosa": ("veg", "gluten", "nuts (cashew/raisin filling in some)"),
 "seekh_kebab": ("non-veg", "", ""),
 "steamed_momo": ("either", "gluten", "soy (sauce)"),
 "thali": ("either", "", "dairy, gluten (varies by thali)"),
 "uttapam": ("veg", "", "dairy (ghee)"),
 "vada_pav": ("veg", "gluten", ""),
}

df = pd.read_excel(INDB).set_index("food_code")
cofid = pd.read_excel(COFID, "1.3 Proximates", header=0).iloc[2:].set_index("Food Code")


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):   # CoFID uses "Tr" (trace) and "N" (not measured)
        return 0.0 if str(v).strip() == "Tr" else None


rows = []
for cls, (code, quality, note) in MATCH.items():
    if cls in COFID_MATCH:
        code, quality, note = None, *COFID_MATCH[cls][1:]
        ccode = COFID_MATCH[cls][0]
    else:
        ccode = None
    diet, contains, may = TAGS[cls]
    row = {"class": cls, "display_name": cls.replace("_", " ").title(), "match": quality,
           "indb_code": code or "", "indb_name": "", "kcal_100g": "", "protein_100g": "", "carbs_100g": "",
           "fat_100g": "", "fibre_100g": "", "source_code": "", "source_name": "", "serving_unit": "", "serving_g": "", "kcal_serving": "",
           "protein_serving": "", "carbs_serving": "", "fat_serving": "", "fibre_serving": "",
           "per100_check": "", "serving_check": "", "note": note,
           "diet": diet, "contains": contains, "may_contain": may,
           "tags_source": "typical recipe (not from a nutrition database)",
           "source": "INDB 2024.11" if code else ("UK CoFID 2021" if ccode else "")}
    if ccode:
        r = cofid.loc[ccode]
        kcal, p, c, f = (num(r[k]) for k in ("Energy (kcal) (kcal)", "Protein (g)", "Carbohydrate (g)", "Fat (g)"))
        fib = num(r["AOAC fibre (g)"])
        row.update(indb_code="", indb_name="", source_code=ccode, source_name=r["Food Name"],
                   kcal_100g=round(kcal), protein_100g=round(p, 1), carbs_100g=round(c, 1), fat_100g=round(f, 1),
                   fibre_100g="" if fib is None else round(fib, 1))
        problems = []
        if kcal and abs(4 * p + 4 * c + 9 * f - kcal) / kcal > 0.15:
            problems.append(f"energy {kcal:.0f} vs macros {4*p+4*c+9*f:.0f}")
        if f > 40:
            problems.append(f"{f:.0f} g fat/100 g")
        row["per100_check"] = "ok" if not problems else "SUSPECT: " + "; ".join(problems)
        row["serving_check"] = "no serving size in source"
    if code:
        r = df.loc[code]
        kcal, p, c, f, fib = (float(r[k]) for k in ("energy_kcal", "protein_g", "carb_g", "fat_g", "fibre_g"))
        row.update(indb_name=r["food_name"], source_code=code, source_name=r["food_name"], kcal_100g=round(kcal), protein_100g=round(p, 1),
                   carbs_100g=round(c, 1), fat_100g=round(f, 1), fibre_100g=round(fib, 1))
        # Check 1: energy must agree with macros (4 kcal/g protein & carbs, 9 kcal/g fat), within 15%
        from_macros = 4 * p + 4 * c + 9 * f
        problems = []
        if kcal and abs(from_macros - kcal) / kcal > 0.15:
            problems.append(f"energy {kcal:.0f} vs macros {from_macros:.0f}")
        # Check 2: >40 g fat per 100 g in a cooked dish means frying oil was likely counted in full
        if f > 40:
            problems.append(f"{f:.0f} g fat/100 g (frying oil likely counted in full)")
        row["per100_check"] = "ok" if not problems else "SUSPECT: " + "; ".join(problems)
        if pd.notna(r["unit_serving_energy_kcal"]) and kcal:
            sg = float(r["unit_serving_energy_kcal"]) / kcal * 100
            row.update(serving_unit=r["servings_unit"] if pd.notna(r["servings_unit"]) else "serving",
                       serving_g=round(sg), kcal_serving=round(float(r["unit_serving_energy_kcal"])),
                       protein_serving=round(float(r["unit_serving_protein_g"]), 1),
                       carbs_serving=round(float(r["unit_serving_carb_g"]), 1),
                       fat_serving=round(float(r["unit_serving_fat_g"]), 1),
                       fibre_serving=round(float(r["unit_serving_fibre_g"]), 1))
            # Check 3: plausible weight for one serving of this kind of unit
            unit = str(row["serving_unit"]).lower()
            limits = {"piece": 200, "small bowl": 300, "gulab jamun": 80, "kulfi": 150, "samosa": 150, "idli": 80,
                      "chapati": 60, "naan": 120, "kebab": 120, "kabab": 120, "uttapam": 250,
                      "parantha": 150, "triangle": 120, "dosa": 300, "bhatura": 120}
            limit = limits.get(unit, 700)
            row["serving_check"] = "ok" if sg <= limit else f"SUSPECT: {sg:.0f} g for one {unit}"
        else:
            row["serving_check"] = "no serving size in INDB"
    rows.append(row)

with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"wrote {OUT}: {len(rows)} dishes")
