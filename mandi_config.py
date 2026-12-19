"""Shared label config for the Mandi Lot Extractor.

Single source of truth for the schema enums and unit conversions used by
validate_dataset.py and evaluate.py. Keep the Blueprint rules in sync with this file.
"""

from __future__ import annotations

# Conversion factors to kilograms.
# maund ("man"): regional values vary (e.g. 37.32 kg British-standard, 40 kg common
# trade usage). This project fixes ONE convention: 40 kg. State it in the model card.
UNIT_TO_KG: dict[str, float] = {
    "kg": 1.0,
    "quintal": 100.0,
    "tonne": 1000.0,
    "maund": 40.0,
}

# "bag" has no fixed weight: weight_kg is computed only when bag_weight_kg is stated.
UNITS: tuple[str, ...] = (*UNIT_TO_KG.keys(), "bag")

# Commodity -> common local names (Hindi / Marathi / Telugu, romanized + Devanagari examples).
# Used for prompts and the data card; the model must output the canonical key.
COMMODITIES: dict[str, list[str]] = {
    "wheat": ["gehu", "gehun", "gahu", "गेहूं", "गहू", "godhumalu"],
    "soybean": ["soyabean", "soya", "सोयाबीन"],
    "cotton": ["kapas", "कपास", "kapus", "कापूस", "patti"],
    "onion": ["pyaz", "pyaj", "प्याज", "kanda", "कांदा", "ullipayalu"],
    "tur": ["arhar", "toor", "tuvar", "तूर", "अरहर", "kandulu"],
    "chana": ["chickpea", "harbhara", "हरभरा", "चना", "sanagalu"],
    "paddy": ["dhan", "धान", "bhat", "vadlu"],
    "maize": ["makka", "makai", "मक्का", "mokkajonna"],
    "turmeric": ["haldi", "halad", "हल्दी", "हळद", "pasupu"],
    "groundnut": ["moongphali", "shengdana", "मूंगफली", "शेंगदाणा", "verusenaga"],
}

GRADES: tuple[str, ...] = ("A", "B", "C", "FAQ")

AMBIGUITY_FLAGS: tuple[str, ...] = (
    "quantity_missing",
    "unit_unclear",
    "bag_weight_missing",
    "price_missing",
    "price_unit_unclear",
    "commodity_unclear",
)

# Broad sanity bounds (INR per quintal) to reject obviously broken generated rows.
# These are NOT market prices; widen them if valid rows get rejected.
PRICE_BOUNDS_INR_PER_QUINTAL: tuple[float, float] = (300.0, 60000.0)

OUTPUT_FIELDS: tuple[str, ...] = (
    "commodity",
    "variety",
    "quantity",
    "unit",
    "bag_weight_kg",
    "weight_kg",
    "grade",
    "asking_price_inr_per_quintal",
    "mandi",
    "ambiguities",
)

# Tolerance for float comparisons on weights / prices.
REL_TOL = 0.005
