"""Clean an Adaption dataset export for training.

Reads the CSV export (columns: enhanced_prompt, enhanced_completion), applies
the schema checks from validate_dataset.py plus content checks:

  * strips instruction wrappers ("Parse this:", "Extract lot metadata into JSON: '...'")
  * rejects off-scope crops (okra, mustard, sugarcane, ...) and non-Indian places
  * rejects persona / meta chatter and over-long messages
  * rejects rows whose label contradicts the commodity named in the message
    (e.g. "vadlu" labelled tur), or that name two different target commodities

Writes:
  <out-dir>/train.jsonl       {"id", "lang", "input", "output"}   (for evaluation / records)
  <out-dir>/train.csv         prompt, completion                    (compact JSON, for re-upload)
  <out-dir>/rejected.jsonl    every rejected row with its reasons
  <out-dir>/report.json       counts for the model card

Usage:
    python clean_dataset.py data/raw/mandi_lot_json_extraction.csv --out-dir data/clean
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from validate_dataset import validate_output

MAX_WORDS = 55

# Words that name each target commodity in a message (romanized: whole-word match).
COMMODITY_TERMS: dict[str, list[str]] = {
    "wheat": ["wheat", "gehu", "gehun", "gehoon", "gahu", "godhumalu", "गेहूं", "गेहूँ", "गहू", "గోధుమ"],
    "soybean": ["soybean", "soyabean", "soya bean", "soy bean", "soya", "soyabin", "सोयाबीन", "సోయా"],
    "cotton": ["cotton", "kapas", "kapaas", "kapus", "patti", "pathi", "कपास", "कापूस", "పత్తి"],
    "onion": ["onion", "kanda", "pyaz", "pyaaz", "pyaj", "ullipayalu", "ullipaya", "प्याज", "कांदा", "ఉల్లి"],
    "tur": ["tur", "toor", "tuvar", "arhar", "pigeon pea", "kandulu", "तूर", "अरहर", "తుర్", "కందులు"],
    "chana": ["chana", "channa", "chickpea", "harbhara", "bengal gram", "senagalu", "sanagalu", "चना", "हरभरा", "శనగ"],
    "paddy": ["paddy", "dhan", "dhaan", "vadlu", "धान", "భాత్", "వడ్లు"],
    "maize": ["maize", "makka", "makai", "maka", "corn", "mokkajonna", "मक्का", "मका", "మొక్కజొన్న"],
    "turmeric": ["turmeric", "haldi", "haldee", "halad", "pasupu", "हल्दी", "हळद", "పసుపు"],
    "groundnut": ["groundnut", "peanut", "moongphali", "moongfali", "mungfali", "shengdana", "verusenaga",
                  "मूंगफली", "शेंगदाणा", "వేరుశెనగ"],
}

OFF_SCOPE_TERMS = [
    "okra", "bhindi", "mustard", "rai", "sarson", "potato", "aloo", "tomato", "marigold", "genda", "flower",
    "flowers", "sugarcane", "ganna", "bajra", "millet", "jowar", "ragi", "coriander", "dhaniya", "jaggery",
    "gud", "sesame", "til", "beniseed", "sunflower", "rajma", "kidney bean", "moong", "green gram", "urad",
    "masoor", "lentil", "compost", "manure", "fodder", "chilli", "mirchi", "garlic", "lahsun", "banana",
    "mango", "grapes", "tea", "coffee", "rubber", "jute", "chawal", "crossandra", "moringa", "cumin", "jeera",
    "castor", "cashew", "coconut", "barley",
]

NON_INDIA_TERMS = [
    "nigeria", "kogi", "benue", "onitsha", "makurdi", "lga", "istanbul", "turkish", "balkan", "tsukuba",
    "japan", "japanese", "wagyu", "kenya", "ghana", "africa", "pakistan", "bangladesh", "nepal",
]

PERSONA_PATTERNS = [
    r"\bexpert\b", r"diagnostician", r"pathologist", r"specializ", r"specialis", r"translat", r"from my desk",
    r"officer\b", r"researcher", r"\bacademic\b", r"preserving tone", r"lexicon", r"\bphenotyp", r"genetic",
    r"\bjson\b", r"\bextract\b", r"\bparse\b", r"\bflag\b", r"structure this", r"record with",
]

WRAPPER_RE = re.compile(
    r"^\s*(?:parse(?: this| the following)?|extract[^:]{0,60}|convert[^:]{0,40}|structured json needed"
    r"|incomplete message from [^:]{0,40}|json[^:]{0,40})\s*:\s*",
    re.IGNORECASE,
)


def _has_term(text: str, term: str) -> bool:
    if term.isascii():
        return re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", text) is not None
    return term in text


def strip_wrapper(text: str) -> str:
    text = WRAPPER_RE.sub("", text.strip())
    text = text.strip().rstrip(",").strip()
    if len(text) >= 2 and text[0] in "\"'" and text[-1] in "\"'":
        text = text[1:-1].strip()
    return text


def parse_completion(raw: str) -> Any:
    """Parse a completion; unwrap a single ```json fence if present. None if invalid."""
    raw = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _reason_key(err: str) -> str:
    err = err.split("(")[0]
    return "weight_mismatch" if err.startswith("weight_kg=") else err


def detect_lang(text: str) -> str:
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "telugu_script"
    if re.search(r"[\u0900-\u097F]", text):
        return "devanagari"
    return "latin"


PRICE_RE = re.compile(r"(rate|price|bhav|bhaav|asking|भाव|रेट|ధర)[^0-9]{0,20}(\d[\d,]*)")
PRICE_UNIT_RE = re.compile(
    r"(per\s*(quintal|qtl|kg|kilo|maund|man|tonne|ton)|/\s*(q|qtl|quintal|kg)|quintal|qtl|kwintal|kilo|\bkg\b"
    r"|\bman\b|maund|tonne|क्विंटल|किलो|मन|मण|క్వింటాల్|కిలో)"
)


def is_bare_price(low: str) -> bool:
    """True when the message states a price without saying what it is per."""
    m = PRICE_RE.search(low)
    return bool(m) and not PRICE_UNIT_RE.search(low[m.end(): m.end() + 25])


def content_errors(text: str, out: dict[str, Any]) -> list[str]:
    low = text.lower()
    errors: list[str] = []
    if len(text.split()) > MAX_WORDS:
        errors.append("too_long")
    if any(_has_term(low, t) for t in OFF_SCOPE_TERMS):
        errors.append("off_scope_crop")
    if any(_has_term(low, t) for t in NON_INDIA_TERMS):
        errors.append("non_india")
    if any(re.search(p, low) for p in PERSONA_PATTERNS):
        errors.append("persona_or_meta_text")
    if _has_term(low, "rice") and not any(_has_term(low, t) for t in COMMODITY_TERMS["paddy"]):
        errors.append("off_scope_crop")

    if is_bare_price(low) and out.get("asking_price_inr_per_quintal") is None \
            and "price_unit_unclear" in (out.get("ambiguities") or []):
        errors.append("bare_price_marked_unclear")

    named = {c for c, terms in COMMODITY_TERMS.items() if any(_has_term(low, t.lower()) for t in terms)}
    label = out.get("commodity") if isinstance(out, dict) else None
    if len(named) > 1:
        errors.append("multiple_commodities_named")
    elif len(named) == 1:
        (only,) = named
        if label != only:
            errors.append(f"label_contradicts_message({only}->{label})")
    elif label is not None:
        errors.append("label_without_commodity_word")
    return sorted(set(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export_csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--test-gold", type=Path, default=Path("data/test_gold.jsonl"),
                        help="test set to check for overlap with training rows (skipped if missing)")
    args = parser.parse_args()

    csv.field_size_limit(10**8)
    with args.export_csv.open(encoding="utf-8-sig", newline="") as fh:
        records = list(csv.DictReader(fh))

    test_inputs: set[str] = set()
    if args.test_gold.exists():
        with args.test_gold.open(encoding="utf-8") as fh:
            test_inputs = {" ".join(json.loads(l)["input"].lower().split()) for l in fh if l.strip()}

    kept, rejected, seen = [], [], set()
    reasons: Counter[str] = Counter()
    for idx, rec in enumerate(records, start=1):
        raw_in = rec.get("enhanced_prompt") or rec.get("prompt") or ""
        raw_out = rec.get("enhanced_completion") or rec.get("completion") or ""
        text = strip_wrapper(raw_in)
        out = parse_completion(raw_out)

        errs = [e.split(":")[0] for e in validate_output(out)] if out is not None else ["invalid_json"]
        if text and out is not None:
            errs += content_errors(text, out)
        if not text:
            errs.append("empty_input")
        key = " ".join(text.lower().split())
        if key in seen:
            errs.append("duplicate")
        if key in test_inputs:
            errs.append("overlaps_test_set")
        seen.add(key)

        if errs:
            reasons.update(set(_reason_key(e) for e in errs))
            rejected.append({"row": idx, "errors": sorted(set(errs)), "input": raw_in, "output": raw_out})
        else:
            kept.append({"id": f"g{idx:05d}", "lang": detect_lang(text), "input": text, "output": out})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out_dir / "train.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["prompt", "completion"])
        for row in kept:
            writer.writerow([row["input"], json.dumps(row["output"], ensure_ascii=False)])
    with (args.out_dir / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        for row in rejected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "total": len(records),
        "kept": len(kept),
        "rejected": len(rejected),
        "reject_reasons": dict(reasons.most_common()),
        "kept_by_commodity": dict(Counter(str(r["output"]["commodity"]) for r in kept).most_common()),
        "kept_by_script": dict(Counter(r["lang"] for r in kept).most_common()),
        "kept_by_unit": dict(Counter(str(r["output"]["unit"]) for r in kept).most_common()),
        "kept_with_flags": sum(1 for r in kept if r["output"]["ambiguities"]),
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
