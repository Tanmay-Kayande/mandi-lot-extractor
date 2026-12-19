"""Build the hand-labelled gold test set from a simple spreadsheet (CSV).

You write each message and a few short label columns; this script computes
weight_kg and asking_price_inr_per_quintal and writes data/test_gold.jsonl.

CSV columns (header row required; leave a cell empty for null):
    id, lang, input, commodity, variety, quantity, unit, bag_weight_kg,
    grade, price, price_per, mandi, flags

    price_per : kg | quintal | maund | tonne   (what the stated price is per)
    flags     : ambiguity flags separated by ";" e.g. "bag_weight_missing;price_missing"

Usage:
    python build_test_set.py data/test_sheet.csv --out data/test_gold.jsonl
Then always run:
    python validate_dataset.py data/test_gold.jsonl --out-dir data/validated
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from mandi_config import UNIT_TO_KG

PRICE_TO_PER_QUINTAL = {"kg": 100.0, "quintal": 1.0, "maund": 2.5, "tonne": 0.1}


def _num(cell: str) -> float | int | None:
    cell = cell.strip().replace(",", "")
    if not cell:
        return None
    value = float(cell)
    return int(value) if value.is_integer() else value


def _str(cell: str) -> str | None:
    cell = cell.strip()
    return cell or None


def _round(value: float) -> float | int:
    value = round(value, 2)
    return int(value) if float(value).is_integer() else value


def build_row(rec: dict[str, str]) -> dict[str, Any]:
    unit = _str(rec.get("unit", ""))
    qty = _num(rec.get("quantity", ""))
    bag_kg = _num(rec.get("bag_weight_kg", ""))
    flags = [f.strip() for f in rec.get("flags", "").split(";") if f.strip()]

    weight: float | int | None = None
    if qty is not None and unit in UNIT_TO_KG:
        weight = _round(qty * UNIT_TO_KG[unit])
    elif qty is not None and unit == "bag" and bag_kg is not None:
        weight = _round(qty * bag_kg)

    price, price_per = _num(rec.get("price", "")), _str(rec.get("price_per", ""))
    price_q: float | int | None = None
    if price is not None:
        if price_per in PRICE_TO_PER_QUINTAL:
            price_q = _round(price * PRICE_TO_PER_QUINTAL[price_per])
        elif price_per is not None:
            raise ValueError(f"unknown price_per {price_per!r}")
        # price stated but price_per empty -> stays null; needs price_unit_unclear flag

    return {
        "id": rec["id"].strip(),
        "lang": rec["lang"].strip(),
        "input": rec["input"].strip(),
        "output": {
            "commodity": _str(rec.get("commodity", "")),
            "variety": _str(rec.get("variety", "")),
            "quantity": qty,
            "unit": unit,
            "bag_weight_kg": bag_kg,
            "weight_kg": weight,
            "grade": _str(rec.get("grade", "")),
            "asking_price_inr_per_quintal": price_q,
            "mandi": _str(rec.get("mandi", "")),
            "ambiguities": flags,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/test_gold.jsonl"))
    args = parser.parse_args()

    rows, problems = [], 0
    with args.sheet.open(encoding="utf-8-sig", newline="") as fh:
        for line_no, rec in enumerate(csv.DictReader(fh), start=2):
            if not (rec.get("input") or "").strip():
                continue
            try:
                rows.append(build_row(rec))
            except (ValueError, KeyError) as exc:
                problems += 1
                print(f"line {line_no}: {exc}", file=sys.stderr)

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        print("error: duplicate ids in sheet", file=sys.stderr)
        problems += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.out} ({problems} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
