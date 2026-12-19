"""Merge an Adaption "Translate" export back into a clean training set.

The Translate job also translated the JSON labels ("commodity": "मका", "unit": "पोता").
The label of a translated row must equal the label of the English row it came from,
so this script matches every translated row to its original by its numbers and
flags and restores the original English completion. Rows that cannot be matched
to exactly one label are dropped.

Extra checks (applied to originals; translations inherit the decision):
  * commodity null is kept only when the message names no crop at all
    ("maal tayar hai", "stock ready"); otherwise it is an off-scope crop
  * a bare price ("rate 1200") must be labelled as that number per quintal
  * the translated message must still contain the quantity and price numbers

Usage:
    python merge_translations.py data/raw/expanded.csv --out-dir data/final
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from clean_dataset import COMMODITY_TERMS, PRICE_RE, content_errors, is_bare_price, parse_completion
from validate_dataset import validate_output

GENERIC_LOT_WORDS = [
    "maal", "mal", "stock", "produce", "lot", "sarakku", "saraku", "fasal", "crop", "pik", "pika",
    "माल", "स्टॉक", "फसल", "पीक", "లాట్", "సరుకు", "పంట",
]
DIGIT_MAP = str.maketrans("०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "01234567890123456789")

# Native-script commodity names the translator used in labels, for tie-breaking only.
NATIVE_COMMODITY = {c: [t for t in terms if not t.isascii()] for c, terms in COMMODITY_TERMS.items()}
NATIVE_COMMODITY["maize"] += ["मका", "मक्का", "मकई"]
NATIVE_COMMODITY["chana"] += ["हरभरा", "चणा", "శెనగలు", "శనగలు", "సెనగలు"]
NATIVE_COMMODITY["soybean"] += ["सोया", "సోయాబీన్"]
NATIVE_COMMODITY["paddy"] += ["भात", "వరి"]
NATIVE_COMMODITY["tur"] += ["तुअर", "తూర్", "కంది"]


def _num_key(value: Any) -> str:
    return "" if value is None else f"{float(value):.2f}"


def signature(out: dict[str, Any]) -> tuple[str, ...]:
    return (
        _num_key(out.get("quantity")),
        _num_key(out.get("bag_weight_kg")),
        _num_key(out.get("weight_kg")),
        _num_key(out.get("asking_price_inr_per_quintal")),
        str(out.get("grade")),
        # flags are compared by count: the translator also translated flag names
        str(len(out.get("ambiguities") or [])),
    )


def canonical_commodity(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    low = value.strip().lower()
    for canon, terms in COMMODITY_TERMS.items():
        if low == canon or any(low == t.lower() for t in terms):
            return canon
    for canon, terms in NATIVE_COMMODITY.items():
        if any(t in value for t in terms):
            return canon
    return None


def commodities_named(text: str) -> set[str]:
    """Target commodities named in a (possibly native-script) message."""
    low = text.lower()
    named = set()
    for canon, terms in COMMODITY_TERMS.items():
        for t in terms + NATIVE_COMMODITY.get(canon, []):
            hit = re.search(rf"(?<![a-z]){re.escape(t.lower())}(?![a-z])", low) if t.isascii() else t in text
            if hit:
                named.add(canon)
                break
    return named


def numbers_in(text: str) -> set[str]:
    text = text.translate(DIGIT_MAP).replace(",", "")
    return {f"{float(n):.2f}" for n in re.findall(r"\d+(?:\.\d+)?", text)}


def original_errors(text: str, out: dict[str, Any]) -> list[str]:
    errs = [e.split(":")[0] for e in validate_output(out)] + content_errors(text, out)
    low = text.lower()
    if out.get("commodity") is None and not any(
        (re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low) if w.isascii() else w in text)
        for w in GENERIC_LOT_WORDS
    ):
        errs.append("null_commodity_names_other_crop")
    if is_bare_price(low):
        m = PRICE_RE.search(low)
        stated = float(m.group(2).replace(",", "")) if m else None
        label = out.get("asking_price_inr_per_quintal")
        if label is not None and stated is not None and abs(label - stated) > 0.01:
            errs.append("bare_price_label_mismatch")
    return sorted(set(errs))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("expanded_csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/final"))
    parser.add_argument("--test-gold", type=Path, default=Path("data/test_gold.jsonl"))
    args = parser.parse_args()

    csv.field_size_limit(10**8)
    with args.expanded_csv.open(encoding="utf-8-sig", newline="") as fh:
        records = list(csv.DictReader(fh))

    test_inputs: set[str] = set()
    if args.test_gold.exists():
        with args.test_gold.open(encoding="utf-8") as fh:
            test_inputs = {" ".join(json.loads(l)["input"].lower().split()) for l in fh if l.strip()}

    originals, translated = [], []
    for rec in records:
        (originals if rec.get("target_language", "original") == "original" else translated).append(rec)

    # Index good originals by label signature.
    by_sig: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    bad_sigs: set[tuple[str, ...]] = set()
    kept, rejected = [], []
    reasons: Counter[str] = Counter()
    for i, rec in enumerate(originals, start=1):
        out = parse_completion(rec["completion"])
        text = rec["prompt"].strip()
        errs = original_errors(text, out) if isinstance(out, dict) else ["invalid_json"]
        if isinstance(out, dict):
            if errs:
                bad_sigs.add(signature(out))
            else:
                by_sig[signature(out)].append(out)
        if errs:
            reasons.update(errs)
            rejected.append({"lang": "original", "errors": errs, "input": text})
        else:
            kept.append({"id": f"o{i:04d}", "lang": "original", "input": text, "output": out})

    for i, rec in enumerate(translated, start=1):
        lang = rec.get("target_language_code") or rec.get("target_language")
        text = rec["prompt"].strip()
        tout = parse_completion(rec["completion"])
        errs: list[str] = []
        match = None
        if not isinstance(tout, dict):
            errs.append("invalid_json")
        else:
            sig = signature(tout)
            if sig in bad_sigs and sig not in by_sig:
                errs.append("source_row_rejected")
            cands = by_sig.get(sig, [])
            canon = canonical_commodity(tout.get("commodity"))
            if canon and len({json.dumps(c, sort_keys=True) for c in cands}) > 1:
                cands = [c for c in cands if c.get("commodity") == canon]
            distinct = {json.dumps(c, sort_keys=True, ensure_ascii=False) for c in cands}
            if len(distinct) > 1:
                named = commodities_named(text)
                if len(named) == 1:
                    cands = [c for c in cands if c.get("commodity") in named]
                    distinct = {json.dumps(c, sort_keys=True, ensure_ascii=False) for c in cands}
            if len(distinct) == 1:
                match = json.loads(next(iter(distinct)))
            elif not errs:
                errs.append("no_unique_source" if distinct else "no_source_match")
            if match is not None:
                nums = numbers_in(text)
                for field in ("quantity", "bag_weight_kg"):
                    if match.get(field) is not None and _num_key(match[field]) not in nums:
                        errs.append(f"translation_lost_{field}")
        key = " ".join(text.lower().split())
        if key in test_inputs:
            errs.append("overlaps_test_set")
        if errs:
            reasons.update(errs)
            rejected.append({"lang": lang, "errors": sorted(set(errs)), "input": text})
        else:
            kept.append({"id": f"{lang}{i:04d}", "lang": lang, "input": text, "output": match})

    # Final safety net: every kept label must pass the schema checks; dedupe inputs.
    final, seen = [], set()
    for row in kept:
        key = " ".join(row["input"].lower().split())
        if key in seen or validate_output(row["output"]):
            reasons["dropped_at_final_check"] += 1
            continue
        seen.add(key)
        final.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for row in final:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out_dir / "train.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["prompt", "completion"])
        for row in final:
            writer.writerow([row["input"], json.dumps(row["output"], ensure_ascii=False)])
    with (args.out_dir / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        for row in rejected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "input_rows": len(records),
        "kept": len(final),
        "kept_by_lang": dict(Counter(r["lang"] for r in final).most_common()),
        "kept_by_commodity": dict(Counter(str(r["output"]["commodity"]) for r in final).most_common()),
        "kept_with_flags": sum(1 for r in final if r["output"]["ambiguities"]),
        "reject_reasons": dict(reasons.most_common()),
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
