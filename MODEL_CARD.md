---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Base
library_name: peft
pipeline_tag: text-generation
language:
  - en
  - hi
  - mr
  - te
tags:
  - lora
  - peft
  - information-extraction
  - json
  - agriculture
  - india
  - multilingual
  - adaption
  - autoscientist
---

# Mandi Lot Extractor (Qwen3-4B-Base + LoRA)

## Summary

A LoRA adapter for `Qwen/Qwen3-4B-Base` that reads a short message from an Indian farmer or commission agent (Hindi, Marathi, Telugu, Hinglish or English, often code-mixed) and returns **one JSON object** describing the produce lot:

`commodity, variety, quantity, unit, bag_weight_kg, weight_kg, grade, asking_price_inr_per_quintal, mandi, ambiguities`

Example:

```
Input : kanda 50 bori hai, 18 rupay kilo
Output: {"commodity": "onion", "variety": null, "quantity": 50, "unit": "bag", "bag_weight_kg": null,
         "weight_kg": null, "grade": null, "asking_price_inr_per_quintal": 1800, "mandi": null,
         "ambiguities": ["bag_weight_missing"]}
```

The bag count has no stated weight, so `weight_kg` is null and flagged rather than guessed.

## Intended use

- Turning WhatsApp or transcribed voice-note messages about a lot for sale into structured records (listings, arrival registers, buyer matching).
- Human-in-the-loop use: the `ambiguities` flags tell a person what to confirm.

**Out of scope:** price advice or price discovery (the price is only what the seller stated, converted to ₹ per quintal); trading or credit decisions; commodities outside the 10 below; raw audio (this model reads text, so speech-recognition errors are not covered); any use where a wrong extraction could cause financial harm without human review.

## Training data

1,594 prompt/completion rows (SFT), made as follows:

1. 1,500 English/Hinglish examples generated with Adaption **Invent a Dataset**.
2. Cleaned to 921 rows with deterministic validators (persona or meta text, off-scope crops, label/flag contradictions, weight arithmetic, price bounds).
3. Translated to Hindi, Marathi and Telugu with Adaption **Translate**.
4. Labels restored from the verified source rows and re-validated, giving 1,594 rows (883 original, 241 Telugu, 236 Hindi, 234 Marathi). The final set has no duplicate inputs.

Commodity coverage: soybean 227, wheat 207, maize 160, cotton 160, onion 155, chana 152, groundnut 135, turmeric 121, tur 120, paddy 117, plus 40 rows with no resolvable commodity. 500 rows carry at least one ambiguity flag.

The data is **synthetic**. It has not been checked against real farmer messages.

## Conventions the model follows

- 1 maund = **40 kg** (fixed; regional values vary).
- A bag has a weight only if the message states it.
- A bare price ("rate 4200") means ₹ per quintal; per-kg, per-maund and per-tonne prices are converted. A price per another unit gives null plus `price_unit_unclear`.
- Never guess: a missing value is null plus an ambiguity flag. Self-corrections use the final value.

## Training

Adaption **AutoScientist**, raw mode (no extra data processing), supervised fine-tuning with LoRA on `Qwen/Qwen3-4B-Base`. Run `293c0290-2715-4377-ae59-77a76621481e` was allowed up to 3 iterations and stopped after **1**, because it reached AutoScientist's own win rate of **0.9012** (target 0.7). That win rate is the platform's internal metric, not the task accuracy reported below.

Hyperparameters chosen by AutoScientist: LoRA rank 64, alpha 128, dropout 0.0, all attention and MLP projection layers (q, k, v, o, gate, up, down), 4 epochs, learning rate 5e-5 with a cosine schedule (warmup 0.05, min LR ratio 0.1), max grad norm 1.0, weight decay 0.01, batch size "max", loss not computed on inputs (`train_on_inputs` false).

## Evaluation

192 hand-written test messages (73 Hinglish, 39 Marathi, 32 Hindi, 28 Telugu, 20 English), never used for training; 0 exact overlap with the training inputs. Scored with `evaluate.py`: "core fields all correct" means commodity, weight_kg, grade and asking price are all right (numbers within 0.5%).

| model | JSON valid | core fields all correct | commodity | weight_kg | price/quintal | ambiguity flags |
|---|---|---|---|---|---|---|
| Qwen3-4B-Base, prompted with schema and rules | TBD | TBD | TBD | TBD | TBD | TBD |
| **+ this adapter**, raw message only | TBD | TBD | TBD | TBD | TBD | TBD |
| + this adapter, with the rules prompt | TBD | TBD | TBD | TBD | TBD | TBD |

*Numbers to be filled from `results/*.json`. The baseline is a pretrained base model, not an instruction-tuned one, so it understates what a good prompt on an instruct model can do.*

## Limitations

- **Synthetic training data**: wording is cleaner than real voice-note transcripts.
- **Unit variation**: the maund is fixed at 40 kg; other regional values or local units (candy, bale, "bori" weights) are not modelled.
- **10 commodities only**; anything else should give a null commodity with `commodity_unclear`, but this is not guaranteed.
- **No real speech-recognition noise.** Test and training text are typed text.
- Small test set (192), so per-language and per-commodity differences of a few points are not reliable.
- Outputs should be validated against the schema; the model can still return malformed JSON.

## Usage

```python
import json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_id = "Qwen/Qwen3-4B-Base"
adapter_id = "<your-hf-username>/mandi-lot-extractor"   # TBD: set after upload

tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter_id).eval()

message = "kanda 50 bori hai, 18 rupay kilo"
prompt = tok.apply_chat_template([{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**ids, max_new_tokens=256, do_sample=False)
text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
print(json.loads(text))   # validate the keys before using the result
```

The adapter was trained on the raw message as the prompt, with no system prompt.

## Reproduce

Code, cleaning and merge scripts, the test set, the evaluation notebook and commands are in the project repository (TBD link). See its README.

## Credits and licence

Training data generation and translation: **Adaption** (Adaptive Data: Invent, Translate). Training: **Adaption AutoScientist**. Base model: **Qwen3-4B-Base** by the Qwen team, Apache-2.0 (verified on its Hugging Face page); this adapter is released under Apache-2.0.

Built for the Adaptive Intelligence Challenge (Adaption × HackCulture).
