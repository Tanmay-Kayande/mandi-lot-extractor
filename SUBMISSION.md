# Submission: Adaptive Intelligence Challenge (HackCulture × Adaption)

Deadline: 19 Dec 2026, 11:59 PM IST. Target: submit by 10:30 PM IST.

## Idea description (for the form; ~170 words)

Mandi Lot Extractor turns a farmer's or commission agent's message into one JSON record of the produce lot: commodity, variety, quantity, unit, weight in kg, grade, asking price per quintal, mandi and a list of ambiguities. Messages come in Hindi, Marathi, Telugu, Hinglish or English, often code-mixed, as WhatsApp text or transcribed voice notes. The model follows trade conventions (one maund is 40 kg, a bare price means rupees per quintal) and never guesses: a missing bag weight or price becomes null plus a flag, so a human only confirms what is unclear. I built the dataset with Adaption's Adaptive Data: Invent generated 1,500 examples, my validators kept 921, Translate added Hindi, Marathi and Telugu, and a label-restoring merge produced 1,594 verified rows. AutoScientist trained a LoRA adapter on Qwen3-4B-Base. I measured it against the prompted base model on 192 hand-written test messages that were never used for training. The adapter, dataset scripts, evaluation notebook and model card are public on Hugging Face and Kaggle.

(Word count is checked below. Replace "measured" with the real result once `results/*.json` exists, for example "raised core-field accuracy from X% to Y%".)

## Checklist

- [ ] AutoScientist run finished; `best-checkpoint.tgz` downloaded (run id `293c0290-2715-4377-ae59-77a76621481e`)
- [ ] Kaggle evaluation notebook run; `results/*.json` and `preds/` saved
- [ ] Numbers copied into README.md and MODEL_CARD.md (replace every TBD)
- [ ] Hugging Face model link: TBD
- [ ] Kaggle model link: TBD
- [ ] Kaggle notebook link (public): TBD
- [ ] GitHub link: TBD (check `.gitignore` first: `.env`, `data/raw/`, `preds/`, `*.tgz`)
- [ ] Adaption Visualize screenshots: commodity and language mix, unit mix, ambiguity-flag share, near-duplicates (saved in `docs/visualize/`)
- [ ] Adaptive Data screenshots or links: Invent and Translate runs
- [ ] AutoScientist screenshot: run page with win rate per iteration
- [ ] Final review: no secrets, no broken links, numbers match `results/*.json`, 0 test/train overlap
- [ ] Form submitted by 10:30 PM IST
