import json, os, sys
sys.path.insert(0, os.getcwd())
from mandi_config import UNIT_TO_KG, COMMODITIES, UNITS
from evaluate import parse_prediction
CANON = {}
for c, names in COMMODITIES.items():
    CANON[c] = c
    for n in names:
        CANON[n.lower()] = c
EXTRA = {"chickpea": "chana", "pigeon pea": "tur", "arhar": "tur", "rice": "paddy", "corn": "maize", "soya": "soybean", "peanut": "groundnut"}
CANON.update(EXTRA)
def post(o):
    if not isinstance(o, dict):
        return o
    o = dict(o)
    c = o.get("commodity")
    if isinstance(c, str):
        o["commodity"] = CANON.get(c.strip().lower(), c.strip().lower() if c.strip().lower() in COMMODITIES else c)
    if o.get("unit") not in UNITS:
        o["unit"] = None
    q, u, b = o.get("quantity"), o.get("unit"), o.get("bag_weight_kg")
    if u != "bag":
        b = o["bag_weight_kg"] = None
    w = None
    if isinstance(q, (int, float)) and u in UNIT_TO_KG:
        w = q * UNIT_TO_KG[u]
    elif isinstance(q, (int, float)) and u == "bag" and isinstance(b, (int, float)):
        w = q * b
    if w is not None:
        w = round(w, 2)
        w = int(w) if float(w).is_integer() else w
    o["weight_kg"] = w
    f = [x for x in (o.get("ambiguities") or []) if isinstance(x, str)]
    s = set(f)
    if q is not None: s.discard("quantity_missing")
    if u is not None: s.discard("unit_unclear")
    if b is not None: s.discard("bag_weight_missing")
    if o.get("asking_price_inr_per_quintal") is not None: s.discard("price_missing")
    if o.get("commodity") is not None: s.discard("commodity_unclear")
    if q is None: s.add("quantity_missing")
    if u == "bag" and b is None: s.add("bag_weight_missing")
    if o.get("asking_price_inr_per_quintal") is None and "price_unit_unclear" not in s: s.add("price_missing")
    if o.get("commodity") is None: s.add("commodity_unclear")
    o["ambiguities"] = sorted(s)
    for k in ("commodity","variety","quantity","unit","bag_weight_kg","weight_kg","grade","asking_price_inr_per_quintal","mandi","ambiguities"):
        o.setdefault(k, None)
    return o
def postprocess_file(src, dst):
    with open(src, encoding="utf-8") as fh, open(dst, "w", encoding="utf-8") as out:
        for line in fh:
            p = json.loads(line)
            o = parse_prediction(p["prediction"])
            p["prediction"] = json.dumps(post(o), ensure_ascii=False) if o is not None else p["prediction"]
            out.write(json.dumps(p, ensure_ascii=False) + "\n")
