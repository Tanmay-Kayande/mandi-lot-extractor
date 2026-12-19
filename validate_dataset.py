"""Validate generated training rows and split them into clean / rejected files.

Input: JSONL, one row per line: {"id": ..., "lang": ..., "input": "<message>", "output": {...}}
       ("output" may also be a JSON string.)

Usage:
    python validate_dataset.py data/generated.jsonl --out-dir data/validated
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from mandi_config import (
    AMBIGUITY_FLAGS,
    COMMODITIES,
    GRADES,
    OUTPUT_FIELDS,
    PRICE_BOUNDS_INR_PER_QUINTAL,
    REL_TOL,
    UNIT_TO_KG,
    UNITS,
)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def expected_weight_kg(out: dict[str, Any]) -> float | None:
    """Weight implied by quantity x unit (or bag weight); None when not computable."""
    qty, unit = out.get("quantity"), out.get("unit")
    if not _is_num(qty) or unit is None:
        return None
    if unit == "bag":
        bag_kg = out.get("bag_weight_kg")
        return qty * bag_kg if _is_num(bag_kg) else None
    factor = UNIT_TO_KG.get(unit)
    return qty * factor if factor is not None else None


def validate_output(out: Any) -> list[str]:
    """Return a list of error strings; empty means the label is consistent."""
    if not isinstance(out, dict):
        return ["output is not an object"]

    errors: list[str] = []
    missing = [f for f in OUTPUT_FIELDS if f not in out]
    extra = [f for f in out if f not in OUTPUT_FIELDS]
    if missing:
        errors.append(f"missing fields: {missing}")
    if extra:
        errors.append(f"unexpected fields: {extra}")

    flags = out.get("ambiguities")
    if not isinstance(flags, list) or any(f not in AMBIGUITY_FLAGS for f in flags):
        errors.append(f"bad ambiguities: {flags!r}")
        flags = []

    commodity = out.get("commodity")
    if commodity is None:
        if "commodity_unclear" not in flags:
            errors.append("commodity null without commodity_unclear flag")
    elif commodity not in COMMODITIES:
        errors.append(f"unknown commodity: {commodity!r}")

    unit = out.get("unit")
    if unit is not None and unit not in UNITS:
        errors.append(f"unknown unit: {unit!r}")
    if unit is None and "unit_unclear" not in flags and "quantity_missing" not in flags:
        errors.append("unit null without unit_unclear/quantity_missing flag")

    qty = out.get("quantity")
    if qty is None:
        if "quantity_missing" not in flags:
            errors.append("quantity null without quantity_missing flag")
    elif not _is_num(qty) or qty <= 0:
        errors.append(f"bad quantity: {qty!r}")

    bag_kg = out.get("bag_weight_kg")
    if bag_kg is not None and (not _is_num(bag_kg) or bag_kg <= 0):
        errors.append(f"bad bag_weight_kg: {bag_kg!r}")
    if unit == "bag" and bag_kg is None and "bag_weight_missing" not in flags:
        errors.append("bag without bag_weight_kg and without bag_weight_missing flag")
    if unit != "bag" and bag_kg is not None:
        errors.append("bag_weight_kg set but unit is not bag")

    weight = out.get("weight_kg")
    expected = expected_weight_kg(out)
    if expected is None:
        if weight is not None:
            errors.append(f"weight_kg={weight} but it cannot be computed from quantity/unit")
    elif not _is_num(weight) or not math.isclose(weight, expected, rel_tol=REL_TOL):
        errors.append(f"weight_kg={weight!r}, expected {expected}")

    grade = out.get("grade")
    if grade is not None and grade not in GRADES:
        errors.append(f"bad grade: {grade!r}")

    price = out.get("asking_price_inr_per_quintal")
    if price is None:
        if not {"price_missing", "price_unit_unclear"} & set(flags):
            errors.append("price null without price_missing/price_unit_unclear flag")
    else:
        low, high = PRICE_BOUNDS_INR_PER_QUINTAL
        if not _is_num(price) or not (low <= price <= high):
            errors.append(f"price out of bounds: {price!r}")

    flag_set = set(flags)
    contradictions = {
        "quantity_missing": out.get("quantity") is not None,
        "unit_unclear": out.get("unit") is not None,
        "bag_weight_missing": out.get("bag_weight_kg") is not None,
        "price_missing": out.get("asking_price_inr_per_quintal") is not None,
        "commodity_unclear": out.get("commodity") is not None,
    }
    for flag, value_present in contradictions.items():
        if flag in flag_set and value_present:
            errors.append(f"flag {flag} contradicts a filled value")

    for field in ("variety", "mandi"):
        value = out.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            errors.append(f"bad {field}: {value!r}")

    return errors


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                rows.append({"_line": line_no, "_parse_error": str(exc)})
                continue
            row["_line"] = line_no
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/validated"))
    args = parser.parse_args()

    rows = load_rows(args.input)
    clean, rejected = [], []
    seen_inputs: set[str] = set()
    reasons: Counter[str] = Counter()

    for row in rows:
        if "_parse_error" in row:
            errs = [f"invalid JSON line: {row['_parse_error']}"]
        else:
            out = row.get("output")
            if isinstance(out, str):
                try:
                    out = json.loads(out)
                    row["output"] = out
                except json.JSONDecodeError:
                    out = None
            text = row.get("input")
            errs = [] if isinstance(text, str) and text.strip() else ["empty input"]
            errs += validate_output(out)
            key = " ".join(str(text).lower().split())
            if not errs and key in seen_inputs:
                errs = ["duplicate input"]
            seen_inputs.add(key)

        line = row.pop("_line", None)
        if errs:
            reasons.update(e.split(":")[0] for e in errs)
            rejected.append({"line": line, "errors": errs, "row": row})
        else:
            clean.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    with (args.out_dir / f"{stem}.clean.jsonl").open("w", encoding="utf-8") as fh:
        for row in clean:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out_dir / f"{stem}.rejected.jsonl").open("w", encoding="utf-8") as fh:
        for row in rejected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = len(rows)
    print(f"rows: {total} | clean: {len(clean)} | rejected: {len(rejected)}"
          f" ({len(rejected) / total:.1%})" if total else "no rows")
    for reason, count in reasons.most_common(10):
        print(f"  {count:5d}  {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
