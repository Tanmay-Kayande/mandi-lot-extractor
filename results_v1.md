# Mandi Lot Extractor — evaluation results v1 (frozen)

- Test set: `data/test_gold.jsonl`, 192 hand-written messages (english 20, hindi 32, hinglish 73, marathi 39, telugu 28)
- Base model: `Qwen/Qwen3-4B-Base`; adapter: AutoScientist LoRA (rank 64, 4 epochs, lr 5e-5)
- Hardware: Kaggle, Tesla T4, fp16, greedy decoding, batch 8, max_new_tokens 256
- Fine-tuned run time: 192 rows in 707 s (3,684 ms/message at batch 8)
- Kaggle notebook: notebooka63b2fc846, Version 1 ("v1 baseline vs finetuned results", Quick Save)

Models:
- **baseline** = base model, prompted with the full schema + rules
- **finetuned** = base + adapter, raw message only (as in training)
- **finetuned_with_rules** = base + adapter, same rules prompt as the baseline (apples-to-apples comparison)

## Summary table

| model | JSON valid | core fields all correct | commodity | weight_kg | price/quintal | ambiguity flags |
|---|---|---|---|---|---|---|
| baseline | 99.5% | 37.5% | 58.3% | 74.5% | 80.7% | 26.0% |
| finetuned | 97.9% | 41.7% | 60.9% | 84.4% | 73.4% | 72.9% |
| finetuned_with_rules | 91.7% | 50.5% | 69.3% | 82.3% | 73.4% | 68.8% |

"Core fields" = commodity, weight_kg, grade, asking_price_inr_per_quintal, all correct in the same row.

## Per-field accuracy

| field | baseline | finetuned | finetuned_with_rules |
|---|---|---|---|
| commodity | 58.3% | 60.9% | 69.3% |
| unit | 72.4% | 84.4% | 82.8% |
| grade | 94.8% | 97.9% | 89.1% |
| quantity | 88.0% | 92.7% | 82.8% |
| bag_weight_kg | 93.2% | 94.8% | 91.1% |
| weight_kg | 74.5% | 84.4% | 82.3% |
| asking_price_inr_per_quintal | 80.7% | 73.4% | 73.4% |
| variety | 71.9% | 77.1% | 72.9% |
| mandi | 75.5% | 89.1% | 83.9% |
| ambiguities | 26.0% | 72.9% | 68.8% |

## Per language — core fields all correct (JSON valid in brackets)

| language | n | baseline | finetuned | finetuned_with_rules |
|---|---|---|---|---|
| english | 20 | 85.0% (100.0%) | 70.0% (95.0%) | 65.0% (85.0%) |
| hindi | 32 | 53.1% (96.9%) | 75.0% (96.9%) | 78.1% (96.9%) |
| hinglish | 73 | 31.5% (100.0%) | 26.0% (97.3%) | 47.9% (94.5%) |
| marathi | 39 | 33.3% (100.0%) | 46.2% (100.0%) | 46.2% (87.2%) |
| telugu | 28 | 7.1% (100.0%) | 17.9% (100.0%) | 21.4% (89.3%) |

## Headline (same prompt, adapter only differs)

- Core fields all correct: 37.5% → 50.5% (+13.0 points, +35% relative)
- Ambiguity flags correct: 26.0% → 68.8% (+42.8 points)
- Commodity +11.0, unit +10.4, mandi +8.4, weight_kg +7.8 points
- Biggest language gains: Hindi +25.0, Hinglish +16.4, Marathi +12.9, Telugu +14.3 points

## Regressions and caveats (report honestly)

- Price per quintal fell 80.7% → 73.4% (−7.3 points). Suspected cause (not yet confirmed): some synthetic training rows label per-maund prices whose numbers are per-quintal amounts, teaching the model to multiply by 2.5 too often.
- JSON validity fell to 91.7% with the rules prompt (97.9% without). Likely outputs truncated at 256 new tokens.
- Update (v2 re-run): with max_new_tokens=384 the scores were identical, so truncation is ruled out; the invalid outputs are malformed in other ways.
- English fell 85% → 65%, but n = 20 (one message = 5 points).
- Telugu remains weak (21.4%).
- The baseline is a pretrained base model, not an instruction-tuned one.
- n = 192: differences of a few points are within noise.
