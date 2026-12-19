"""Score model predictions against the hand-labelled test set.

gold:  JSONL {"id", "lang", "input", "output": {...}}
preds: JSONL {"id", "prediction": "<raw model text>"}   (raw text, may contain junk)

Usage:
    python evaluate.py data/test_gold.jsonl preds/baseline.jsonl --name baseline
    python evaluate.py data/test_gold.jsonl preds/finetuned.jsonl --name finetuned --json-out results/finetuned.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from mandi_config import REL_TOL

EXACT_FIELDS = ("commodity", "unit", "grade")
NUMERIC_FIELDS = ("quantity", "bag_weight_kg", "weight_kg", "asking_price_inr_per_quintal")
TEXT_FIELDS = ("variety", "mandi")
# Fields that must all be right for a lot to count as "fully correct".
CORE_FIELDS = ("commodity", "weight_kg", "grade", "asking_price_inr_per_quintal")


def parse_prediction(text: str) -> dict[str, Any] | None:
    """Parse the first JSON object in raw model output; None if invalid."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _norm_text(value: Any) -> str | None:
    return " ".join(value.lower().split()) if isinstance(value, str) else value


def field_correct(field: str, gold: Any, pred: Any) -> bool:
    if field in NUMERIC_FIELDS:
        if gold is None or pred is None:
            return gold is None and pred is None
        try:
            return math.isclose(float(pred), float(gold), rel_tol=REL_TOL)
        except (TypeError, ValueError):
            return False
    if field in TEXT_FIELDS:
        return _norm_text(gold) == _norm_text(pred)
    if field == "ambiguities":
        return set(gold or []) == set(pred or []) if isinstance(pred, (list, type(None))) else False
    return gold == pred


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def score(gold_rows: list[dict[str, Any]], pred_by_id: dict[str, str]) -> dict[str, Any]:
    fields = (*EXACT_FIELDS, *NUMERIC_FIELDS, *TEXT_FIELDS, "ambiguities")
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "json_valid": 0, "core_all": 0, "fields": defaultdict(int)}
    )
    errors: list[dict[str, Any]] = []

    for row in gold_rows:
        gold = row["output"]
        raw = pred_by_id.get(str(row["id"]), "")
        pred = parse_prediction(raw) if raw else None
        for key in ("ALL", f"lang={row.get('lang', 'unknown')}"):
            b = buckets[key]
            b["n"] += 1
            if pred is None:
                continue
            b["json_valid"] += 1
            for f in fields:
                b["fields"][f] += field_correct(f, gold.get(f), pred.get(f))
            b["core_all"] += all(field_correct(f, gold.get(f), pred.get(f)) for f in CORE_FIELDS)
        if pred is None or not all(field_correct(f, gold.get(f), pred.get(f)) for f in CORE_FIELDS):
            errors.append({"id": row["id"], "input": row["input"], "gold": gold, "pred": pred, "raw": raw[:500]})

    report = {}
    for key, b in sorted(buckets.items()):
        n = b["n"]
        report[key] = {
            "n": n,
            "json_valid_rate": b["json_valid"] / n,
            "core_fields_all_correct": b["core_all"] / n,
            "field_accuracy": {f: b["fields"][f] / n for f in fields},
        }
    return {"report": report, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gold", type=Path)
    parser.add_argument("preds", type=Path)
    parser.add_argument("--name", default="model")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    gold_rows = load_jsonl(args.gold)
    pred_by_id = {str(r["id"]): r.get("prediction", "") for r in load_jsonl(args.preds)}
    missing = [r["id"] for r in gold_rows if str(r["id"]) not in pred_by_id]
    if missing:
        print(f"warning: {len(missing)} gold rows have no prediction (scored as invalid)", file=sys.stderr)

    result = score(gold_rows, pred_by_id)
    print(f"== {args.name} ==")
    for key, r in result["report"].items():
        print(f"[{key}] n={r['n']}  json_valid={r['json_valid_rate']:.1%}  "
              f"core_all_correct={r['core_fields_all_correct']:.1%}")
        if key == "ALL":
            for f, acc in r["field_accuracy"].items():
                print(f"    {f:32s} {acc:.1%}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"name": args.name, **result}, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
