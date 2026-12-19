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
| baseline: Qwen3-4B-Base, prompted with schema and rules | 99.5% | 37.5% | 58.3% | 74.5% | 80.7% | 26.0% |
| **fine-tuned**, raw message only | 97.9% | 41.7% | 60.9% | 84.4% | 73.4% | 72.9% |
| fine-tuned + rules prompt | 91.7% | **50.5%** | 69.3% | 82.3% | 73.4% | 68.8% |

Core fields are commodity, weight_kg, grade and asking price. Results are from the evaluation notebook run on Kaggle (v1).

Core fields all correct, per language (baseline → fine-tuned + rules prompt):

| language | n | baseline | fine-tuned + rules |
|---|---|---|---|
| Hindi | 32 | 53.1% | 78.1% |
| Hinglish | 73 | 31.5% | 47.9% |
| Marathi | 39 | 33.3% | 46.2% |
| Telugu | 28 | 7.1% | 21.4% |
| English | 20 | 85.0% | 65.0% |

**What improved, and what got worse (v1):**

- **Headline (same prompt for both models):** core fields 37.5% → 50.5% (+13.0 points) and ambiguity flags 26.0% → 68.8% (+42.8 points). With the raw message instead, core fields reach only 41.7% (+4.2 points, 8 of 192 messages).
- Other same-prompt gains: commodity +11.0, unit +10.4, mandi +8.4 and `weight_kg` +7.8 points (74.5% → 82.3%). Raw-message ambiguity flags reach 72.9%.
- **Regressions:** price per quintal fell from 80.7% to 73.4% in both fine-tuned modes. With the rules prompt, quantity (88.0% → 82.8%) and grade (94.8% → 89.1%) also fell. JSON validity fell from 99.5% to 97.9% (raw) and to **91.7% with the rules prompt**, so about 1 in 12 outputs in that mode cannot be parsed and callers must validate and retry.
- English fell from 85.0% to 65.0%, but English has only 20 messages (4 messages worse); treat it as a warning, not a measured rate. Telugu (28) and the other groups are also small.
- A re-run with a 384-token limit gave identical scores, so the invalid outputs are not caused by truncation. Adding the deterministic post-validator ([post.py](post.py)) gave essentially identical scores (unit +0.5 pts with the post-validator; all other fields unchanged). `weight_kg` did not change, so the model's arithmetic is already right; its weight errors come from misreading quantities or units.
- One training run and one evaluation run; 192 messages, no confidence intervals. The baseline is a pretrained base model, not an instruction-tuned one, so it understates what a good prompt on an instruct model can do.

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

## Links

- Hugging Face model: https://huggingface.co/TanX-07/mandi-lot-extractor-qwen3-4b-lora
- Kaggle model: https://www.kaggle.com/models/tanmaykayande07/mandi-lot-extractor-qwen3-4b-lora
- Kaggle evaluation notebook: https://www.kaggle.com/code/tanmaykayande07/mandi-lot-extractor-baseline-vs-fine-tuned-eval

## Limitations

Synthetic training data, a fixed 40 kg maund, 10 commodities, and no real speech-recognition noise. See [MODEL_CARD.md](MODEL_CARD.md). This is not a price-advice tool.

## Credits

Dataset generation and translation: Adaption (Adaptive Data); training: Adaption AutoScientist. Base model: Qwen3-4B-Base by the Qwen team (Apache-2.0).
