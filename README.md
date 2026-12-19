# Mandi Lot Extractor

A small model that turns a farmer's or commission agent's message into **one JSON object** describing the produce lot they want to sell.

Messages arrive in Hindi, Marathi, Telugu, Hinglish or English, often code-mixed, as WhatsApp text or a transcribed voice note. The output is structured data that a mandi workflow can use directly.

Built for the **Adaptive Intelligence Challenge** (Adaption × HackCulture), using Adaption's Adaptive Data (Invent, Translate) and AutoScientist.

## Example

Input:

```
kanda 50 bori hai, 18 rupay kilo
```

Output:

```json
{"commodity": "onion", "variety": null, "quantity": 50, "unit": "bag", "bag_weight_kg": null,
 "weight_kg": null, "grade": null, "asking_price_inr_per_quintal": 1800, "mandi": null,
 "ambiguities": ["bag_weight_missing"]}
```

The message gives a bag count but no bag weight, so `weight_kg` stays `null` and the gap is flagged instead of guessed. The price of ₹18/kg is converted to ₹1,800 per quintal.

Another, with a self-correction and a regional unit: *"20 maund Chana (Harbhara), Vijay variety, ₹5800 per maund. Wait, no… ₹5500 per maund. Mandi is Indapur."* gives `weight_kg: 800` (20 × 40 kg) and `asking_price_inr_per_quintal: 13750` (₹5,500 per maund × 2.5).

## Schema

`commodity, variety, quantity, unit, bag_weight_kg, weight_kg, grade, asking_price_inr_per_quintal, mandi, ambiguities` (all fields always present).

- `commodity`: wheat, soybean, cotton, onion, tur, chana, paddy, maize, turmeric, groundnut, or null
- `unit`: kg, quintal, tonne, maund, bag, or null
- `grade`: A, B, C, FAQ, or null
- `ambiguities`: any of `quantity_missing`, `unit_unclear`, `bag_weight_missing`, `price_missing`, `price_unit_unclear`, `commodity_unclear`

The single source of truth is [mandi_config.py](mandi_config.py).

## Conventions

- **1 maund = 40 kg.** Regional values differ; this project fixes one.
- **A bag has a weight only if the message states it.** Otherwise `weight_kg` is null and `bag_weight_missing` is flagged.
- **A bare price ("rate 4200") means ₹ per quintal.** Per-kg prices are ×100, per-maund ×2.5, per-tonne ÷10. A price per some other unit (bag, crate, candy) is null with `price_unit_unclear`.
- **Never guess.** A missing value is null plus the matching ambiguity flag.
- **Self-corrections:** the final stated value wins.

## Dataset pipeline

| Step | Tool | Rows |
|---|---|---|
| 1. Generate English/Hinglish examples | Adaption **Invent a Dataset** | 1,500 |
| 2. Clean ([clean_dataset.py](clean_dataset.py)) | my validators | **921** kept, 579 rejected |
| 3. Translate to Hindi, Marathi, Telugu | Adaption **Translate** | 912 translated rows in |
| 4. Restore English labels and re-validate ([merge_translations.py](merge_translations.py)) | my label merge | **1,594** kept, 238 rejected |
| 5. Deduplicate | exact normalized-input check | 0 duplicates found in the final set |

Translation changes only the input text. The JSON label comes from the verified source row, so a translation that lost the quantity or bag weight was rejected rather than kept with a wrong label.

**Cleaning (1,500 → 921), from [data/clean/report.json](data/clean/report.json).** Main rejection reasons: persona or meta text (221), off-scope crop (200), too long (99), a bare price marked unclear (85), a flag that contradicts a filled value (42 + 23 + 14 + 14 + 1), a label that contradicts the message (30), weight mismatch (24), price out of bounds (22), multiple commodities named (21), non-India content (19).

**Merge (1,833 → 1,594), from [data/final/report.json](data/final/report.json).** Rejections: no unique source match (138 + 17), source row rejected (39), commodity null although the text names another crop (19), bare-price label mismatch (19), translation lost bag weight or quantity (2 + 2), invalid JSON (2), final check (1).

**Final training set (1,594 rows):**

- Language: 883 original, 241 Telugu, 236 Hindi, 234 Marathi
- Commodity: soybean 227, wheat 207, maize 160, cotton 160, onion 155, chana 152, groundnut 135, turmeric 121, tur 120, paddy 117, none 40
- Rows carrying at least one ambiguity flag: 500

Files: [data/final/train.jsonl](data/final/train.jsonl) and [data/final/train.csv](data/final/train.csv) (`prompt,completion` columns, used for training).

## Test set

[data/test_gold.jsonl](data/test_gold.jsonl): **192 hand-written messages** (73 Hinglish, 39 Marathi, 32 Hindi, 28 Telugu, 20 English), built from [data/test_sheet.csv](data/test_sheet.csv) by [build_test_set.py](build_test_set.py). They were written by hand, not generated, and never used for training. They include self-corrections, per-maund prices, bags with and without a stated weight, and ambiguous messages. There are 0 exact input overlaps with the training set.

## Training

[AutoScientist](https://docs.adaptionlabs.ai/autoscientist/overview) trained a LoRA adapter on `Qwen/Qwen3-4B-Base` (Apache-2.0) from the 1,594 rows uploaded in **raw mode** (no further Adaptive Data processing; supervised fine-tuning, prompt/completion). The run was allowed 3 iterations and stopped after 1 with AutoScientist's own win rate at 0.9012 (target 0.7); it chose LoRA rank 64, 4 epochs, learning rate 5e-5. That win rate is the platform's internal metric, not the task accuracy in the table below.

[raw_upload_and_train.py](raw_upload_and_train.py) uploads the CSV, lists the available base models and, only with `--launch`, starts the run.

## Results

Baseline = the untrained base model, prompted with the full schema and rules. Fine-tuned = base + adapter, given only the raw message. Scored on the 192 hand-written test messages by [evaluate.py](evaluate.py).

| model | JSON valid | core fields all correct | commodity | weight_kg | price/quintal | ambiguity flags |
|---|---|---|---|---|---|---|
| baseline (prompted) | TBD | TBD | TBD | TBD | TBD | TBD |
| fine-tuned | TBD | TBD | TBD | TBD | TBD | TBD |
| fine-tuned + rules prompt | TBD | TBD | TBD | TBD | TBD | TBD |

*To be filled from `results/*.json` after the evaluation notebook runs. The baseline is a pretrained base model, not an instruction-tuned one, so it is a weak reference.* "Core fields" are commodity, weight_kg, grade and asking price.

## Reproduce

```bash
# 1. Validate the data (stdlib only)
python validate_dataset.py data/final/train.jsonl --out-dir data/validated
python validate_dataset.py data/test_gold.jsonl   --out-dir data/validated   # must show 0 rejected

# 2. Rebuild the dataset from the platform exports in data/raw/ (not in git)
python clean_dataset.py data/raw/mandi_lot_json_extraction.csv --out-dir data/clean
python merge_translations.py data/raw/expanded.csv --out-dir data/final

# 3. Train with AutoScientist (needs ADAPTION_API_KEY in the environment or .env; spends credits)
pip install adaption
python raw_upload_and_train.py data/final/train.csv                       # upload only
python raw_upload_and_train.py --dataset-id <id> --launch \
    --model Qwen/Qwen3-4B-Base --max-iterations 3                         # starts training

# 4. Evaluate: run notebooks/evaluate_baseline_vs_finetuned.ipynb on a Kaggle GPU (T4), then
python evaluate.py data/test_gold.jsonl preds/finetuned.jsonl --name finetuned --json-out results/finetuned.json
```

The adapter and results links will be added here: Hugging Face TBD, Kaggle TBD.

## Limitations

Synthetic training data, a fixed 40 kg maund, 10 commodities, and no real speech-recognition noise. See [MODEL_CARD.md](MODEL_CARD.md). This is not a price-advice tool.

## Credits

Dataset generation and translation: Adaption (Adaptive Data); training: Adaption AutoScientist. Base model: Qwen3-4B-Base by the Qwen team (Apache-2.0).
