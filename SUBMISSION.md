# Submission: Adaptive Intelligence Challenge (HackCulture × Adaption)

Deadline: 19 Dec 2026, 11:59 PM IST. Target: submit by 10:30 PM IST.

## Idea description (for the form; 179 words)

Mandi Lot Extractor turns a farmer's or commission agent's message into one JSON record of the produce lot: commodity, variety, quantity, unit, weight in kg, grade, asking price per quintal, mandi and a list of ambiguities. Messages arrive in Hindi, Marathi, Telugu, Hinglish or English, often code-mixed. The model follows trade conventions (one maund is 40 kg, a bare price means rupees per quintal) and never guesses: a missing bag weight or price becomes null plus a flag, so a person confirms only what is unclear. The dataset was built with Adaption's Adaptive Data: Invent generated 1,500 examples, my validators kept 921, Translate added Hindi, Marathi and Telugu, and a label-restoring merge produced 1,594 verified rows. AutoScientist trained a LoRA adapter on Qwen3-4B-Base. On 192 hand-written test messages never used for training, with the same prompt for both models, core-field accuracy rose from 37.5% to 50.5% and ambiguity flags from 26.0% to 68.8%. Price accuracy fell (80.7% to 73.4%) and JSON validity dropped to 91.7%, so outputs must be validated. Everything is public on Hugging Face, Kaggle and GitHub.

## Checklist

- [x] AutoScientist run finished; checkpoint downloaded (run id `293c0290-2715-4377-ae59-77a76621481e`)
- [x] Kaggle evaluation notebook run (numbers frozen in `results_v1.md`)
- [x] Numbers copied into README.md and MODEL_CARD.md
- [x] Hugging Face model link: https://huggingface.co/TanX-07/mandi-lot-extractor-qwen3-4b-lora
- [x] Kaggle model link: https://www.kaggle.com/models/tanmaykayande07/mandi-lot-extractor-qwen3-4b-lora
- [x] Kaggle notebook link (public): https://www.kaggle.com/code/tanmaykayande07/mandi-lot-extractor-baseline-vs-fine-tuned-eval
- [x] GitHub link: https://github.com/Tanmay-Kayande/mandi-lot-extractor
- [ ] Adaption Visualize screenshots: commodity and language mix, unit mix, ambiguity-flag share, near-duplicates (saved in `docs/visualize/`)
- [ ] Adaptive Data screenshots or links: Invent and Translate runs
- [ ] AutoScientist screenshot: run page with win rate per iteration
- [ ] Final review: no secrets, no broken links, numbers match `results/*.json`, 0 test/train overlap
- [ ] Form submitted by 10:30 PM IST
