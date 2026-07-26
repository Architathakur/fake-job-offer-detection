---
title: JobShield AI
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
---

# JobShield AI

Spot fraudulent job postings. Paste a listing and get a REAL / FAKE verdict with a
confidence score, from a DistilBERT model fine-tuned on the
[Real / Fake Job Posting](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
dataset (17,880 postings, 4.84% fraudulent).

**The model runs entirely in your browser** via [transformers.js](https://github.com/huggingface/transformers.js) —
nothing you paste is uploaded. The quantized model (~65 MB) downloads once from
[`Architath27/jobshield-distilbert`](https://huggingface.co/Architath27/jobshield-distilbert),
is cached, and then works offline.

**Test metrics (held-out set):** accuracy 98.4% · fraud-class F1 84.0% · fraud recall 0.85.
Compared against TF-IDF Logistic Regression (F1 60.6) and an LSTM (F1 55.7).

Predictions are guidance, not a guarantee — always verify a suspicious posting independently.
