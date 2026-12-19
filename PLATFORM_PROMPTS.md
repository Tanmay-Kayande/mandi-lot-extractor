# Mandi Lot Extractor — what to paste into each Adaption tool

Target behaviour: a farmer's or commission agent's message (transcribed voice note or WhatsApp text, Hindi / Marathi / Telugu / Hinglish / English, often code-mixed) → ONE JSON object describing the lot for sale. JSON only, no prose.

## Output schema (every field always present)

```json
{
  "commodity": "wheat | soybean | cotton | onion | tur | chana | paddy | maize | turmeric | groundnut | null",
  "variety": "string or null, e.g. \"lokwan\", \"sharbati\"",
  "quantity": "number as stated, or null",
  "unit": "kg | quintal | tonne | maund | bag | null",
  "bag_weight_kg": "number if unit is bag and the bag weight is stated, else null",
  "weight_kg": "quantity × unit in kg (maund = 40 kg; bag = quantity × bag_weight_kg); null if not computable",
  "grade": "A | B | C | FAQ | null",
  "asking_price_inr_per_quintal": "number, converted to ₹ per quintal (a bare price means per quintal); null if not stated or per an unusual unit",
  "mandi": "market/town name as a string, or null",
  "ambiguities": ["zero or more of: quantity_missing, unit_unclear, bag_weight_missing, price_missing, price_unit_unclear, commodity_unclear"]
}
```

## 1. Invent a Dataset — description

> Build a training dataset for a model that converts messages from Indian farmers and commission agents (arhatiyas) into a structured JSON record of the produce lot they want to sell. Inputs are short, informal transcribed voice notes or WhatsApp messages, as real farmers speak: in Hindi, Marathi, Telugu, Hinglish and English, often code-mixed, with local commodity names (gehu, kanda, harbhara, kapus, vadlu…), local units (quintal, kilo, tonne, man/maund, bori/bag), filler words, spelling mistakes and changes mid-message ("nahi nahi, 40 nahi 45 quintal"). Each output is one JSON object with exactly these fields: commodity, variety, quantity, unit, bag_weight_kg, weight_kg, grade, asking_price_inr_per_quintal, mandi, ambiguities (schema above). Cover 10 commodities: wheat, soybean, cotton, onion, tur, chana, paddy, maize, turmeric, groundnut. About 20% of examples should be deliberately incomplete or unclear (missing price, bag weight not stated, unclear unit) and carry the matching ambiguity flag with null fields instead of guesses. Prices may be stated per kg, per quintal or per maund in the message, but must always be converted to rupees per quintal in the output. Use only fictional names; no phone numbers.

## 2. Blueprint — rules

1. Output only one valid JSON object with exactly the 10 schema fields. No explanation text.
2. Never guess. If a value is not in the message, set it to null and add the matching ambiguity flag.
3. Units: 1 quintal = 100 kg; 1 tonne = 1000 kg; 1 maund ("man") = 40 kg (fixed convention for this dataset); "bag"/"bori" has no fixed weight — compute weight_kg only when the bag weight is stated, otherwise null + bag_weight_missing.
4. weight_kg must equal quantity × the unit factor exactly.
5. Price is always ₹ per quintal: ₹/kg × 100; ₹/maund × 2.5; ₹/tonne ÷ 10. A bare price with no unit ("rate 4200", "2400 ka bhav") follows the mandi convention and means ₹ per quintal. Only when the price is per some other unit (per bag, per candy, per crate, per bale) set null + price_unit_unclear.
6. When the speaker corrects themselves, use the final stated value.
7. commodity must be the canonical English key, whatever local name was used.
8. No real person names, phone numbers, bank details or Aadhaar-like numbers in inputs or outputs.

## 3. Expand

- Languages: Hindi (Devanagari + romanized), Marathi (Devanagari + romanized), Telugu (script + romanized), Hinglish code-mix, English.
- Keep the output JSON identical when only the language of the input changes.
- Aim for a roughly balanced language mix (check it in Visualize).

## 4. AutoScientist — objective

> Train a model that returns exactly one valid JSON object per message following the schema. Optimise for: (1) JSON validity, (2) all core fields correct — commodity, weight_kg, grade, asking_price_inr_per_quintal — with weight and price numerically exact, (3) correct ambiguity flags with null instead of guessed values. Evaluate on the held-out set; report results per language.

## 5. Visualize — questions to ask (screenshot the answers for the write-up)

- What is the distribution of commodities and languages? Any under-represented combinations?
- Which units appear per commodity, and how often is the price stated per kg vs per quintal vs per maund?
- What share of rows has each ambiguity flag?
- Are there near-duplicate inputs?
- Which commodity / language groups does the trained model get wrong most often?

## 6. Hand-labelled test set (do NOT generate this with the platform)

- 150–200 messages written by you, in `data/test_gold.jsonl`: `{"id", "lang", "input", "output"}`.
- Include hard cases: self-corrections, price per maund, bags with/without stated weight, two numbers in one message (quantity and price), local names, typos, Devanagari and romanized script.
- Run `validate_dataset.py` on it too — gold labels must pass the same checks.
- Never put any test message (or a close paraphrase) into training data.

## 7. Evaluation flow

```bash
python validate_dataset.py data/generated.jsonl --out-dir data/validated
python validate_dataset.py data/test_gold.jsonl --out-dir data/validated   # gold must be 0 rejected
python evaluate.py data/test_gold.jsonl preds/baseline.jsonl  --name baseline  --json-out results/baseline.json
python evaluate.py data/test_gold.jsonl preds/finetuned.jsonl --name finetuned --json-out results/finetuned.json
```

Baseline = the untrained base model with the same system prompt (the Blueprint rules + schema) and the same decoding settings.

## 8. Model card outline (Hugging Face + Kaggle)

1. Summary — what it does, one input → output example.
2. Intended use / out of scope (not a price-discovery or trading tool; no price advice).
3. Training data — how it was generated (Invent a Dataset → Expand → Blueprint), validator rejection rate, language and commodity mix (Visualize screenshots).
4. Unit conventions — maund = 40 kg, bags need a stated weight.
5. Evaluation — baseline vs fine-tuned table: JSON validity, core-fields-all-correct, per-field accuracy, per-language breakdown; test set is hand-written and disjoint.
6. Limitations — synthetic training data, regional unit variation, limited commodity list, transcription errors from real ASR not covered.
7. How to use — 10-line code snippet.
8. Reproduce — commands above, versions, license.
