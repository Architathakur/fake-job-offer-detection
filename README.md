<h1 align="center">JobShield AI</h1>

<p align="center">
  <b>Spot fraudulent job postings before you reply.</b><br>
  A fine-tuned <b>DistilBERT</b> classifier — trained on ~18,000 real &amp; scam listings — that runs <b>entirely in your browser</b>.
</p>

<p align="center">
  <a href="https://architath27-jobshield.static.hf.space">
    <img src="https://img.shields.io/badge/Live%20Demo-Try%20it%20now-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Live Demo">
  </a>
</p>

<p align="center">
  <a href="https://www.python.org"><img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://huggingface.co/Architath27/jobshield-distilbert"><img src="https://img.shields.io/badge/Model-DistilBERT-4B8BBE?logo=huggingface&logoColor=white" alt="Model"></a>
  <a href="https://onnxruntime.ai"><img src="https://img.shields.io/badge/ONNX-runs%20in%20browser-005CED?logo=onnx&logoColor=white" alt="ONNX"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3DA639.svg" alt="License: MIT"></a>
</p>

---

## Live Demo

### **[architath27-jobshield.static.hf.space](https://architath27-jobshield.static.hf.space)**

Paste any job posting — title, description, requirements, company profile — and get a **REAL / FAKE** verdict with a calibrated confidence score. The DistilBERT model downloads once (~65 MB, quantized) and runs locally through [transformers.js](https://github.com/huggingface/transformers.js) + WebAssembly, so **nothing you paste is ever uploaded to a server**.

---

## Highlights

- **Three approaches compared** — TF-IDF + Logistic Regression, an LSTM, and a fine-tuned DistilBERT — on the same held-out test set.
- **DistilBERT wins where it matters** — it catches **85%** of fraudulent postings (recall) versus 44% and 40% for the baselines, which is the number that counts when a missed scam reaches a job seeker.
- **Built for severe class imbalance** — only **4.84%** of postings are fraudulent; the transformer is trained with **class-weighted loss** so it doesn't ignore the minority class.
- **Zero-backend deployment** — the model is exported to **ONNX (int8)** and runs client-side. The public app is a **free Hugging Face static Space** — no GPU, no server bill.
- **Privacy-first** — inference happens in the user's browser; job text never leaves the device.

---

## Dataset

**[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)** (Kaggle) — 17,880 postings, of which only **866 (4.84%)** are fraudulent. Six text fields (title, location, description, requirements, company profile, benefits) are cleaned, HTML-stripped, and concatenated into a single input.

<p align="center">
  <img src="assets/realvsfake.jpg" alt="Class distribution: real vs fake postings" width="640">
</p>

---

## Models &amp; Results

All three models were trained and evaluated on the same stratified 80/20 split of 17,880 postings.

| Model | Accuracy | F1 (fraud class) | Recall (fraud) |
|-------|:--------:|:----------------:|:--------------:|
| Logistic Regression (TF-IDF) | 97.23% | 60.56% | 0.44 |
| LSTM | 96.92% | 55.65% | 0.40 |
| **DistilBERT** — *deployed* | **98.43%** | **84.00%** | **0.85** |

On an imbalanced problem like this, accuracy is misleading — every model scores ~97% simply because most postings are genuine. **F1 and recall on the fraud class** are the honest metrics, and DistilBERT leads on both by a wide margin: it flags roughly twice as many real scams as the baselines while keeping false alarms low. That is why it is the deployed model.

---

## How It Works

```
Job posting text
      │
      ▼
Clean & normalize  ──►  HTML strip · URL removal · lowercase · whitespace collapse
      │
      ▼
DistilBERT tokenizer  ──►  max_length = 256
      │
      ▼
Fine-tuned DistilBERT  ──►  softmax  ──►  P(real) / P(fake)  ──►  verdict + confidence
```

- **Training** — `distilbert-base-uncased` fine-tuned for 5 epochs (best-F1 checkpoint), batch size 16, LR 2e-5, class-weighted cross-entropy, mixed precision, on a Kaggle **GPU (2x Tesla T4)**.
- **Export** — the PyTorch model is converted to **ONNX** and **quantized to int8** (255 MB to ~65 MB) with no meaningful loss in accuracy.
- **Deployment** — the quantized model is hosted on the [Hugging Face Hub](https://huggingface.co/Architath27/jobshield-distilbert) and loaded on demand by a **static** Space that runs it in-browser via transformers.js.

---

## Project Structure

```
fake-job-offer-detection/
├── deploy/
│   ├── static-space/              # Live app — in-browser DistilBERT (Hugging Face Space)
│   │   ├── index.html             #   UI + transformers.js inference
│   │   └── README.md
│   ├── design/                    # UI design source
│   └── DEPLOY.md                  # deployment & update guide
│
├── notebook/
│   ├── fake-job1-final.ipynb      # current training notebook (3-model pipeline)
│   └── fake-job-detection.ipynb   # earlier version
│
├── train.py                       # training script (writes model/ + model_metrics.json)
├── app.py                         # local Streamlit UI
├── requirements.txt
└── assets/                        # charts & figures

Created locally, not committed (see Getting Started):
   fake_job_postings.csv           # dataset — download from Kaggle
   model/ + model_metrics.json     # produced by train.py (the model is also on the Hub)
```

---

## Getting Started

The live app needs nothing — just open the [demo](https://architath27-jobshield.static.hf.space). To reproduce or retrain the models locally:

**1. Install**
```bash
git clone https://github.com/Architathakur/fake-job-offer-detection.git
cd fake-job-offer-detection
pip install -r requirements.txt
```

**2. Get the dataset** — download `fake_job_postings.csv` from the
[Kaggle dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
and place it in the project root.

**3. Train** — writes the fine-tuned DistilBERT to `model/` and metrics to `model_metrics.json`:
```bash
python train.py
```
> Fine-tuning DistilBERT is GPU-intensive. The notebooks in `notebook/` are set up to run on **Kaggle with a GPU** — this is how the deployed model was trained ([Kaggle kernel](https://www.kaggle.com/code/architathakur/fake-job1-autorun)).

**4. Run the local Streamlit app (optional)** — reads the `model/` and `model_metrics.json` from step 3:
```bash
streamlit run app.py
```

**Run the deployed web frontend locally (optional)** — the exact static app that's live; it loads the model from the Hub, so no local training is needed:
```bash
cd deploy/static-space
python -m http.server 8000   # then open http://localhost:8000
```

---

## Tech Stack

**ML / NLP:** PyTorch · Hugging Face Transformers · scikit-learn · TensorFlow/Keras (LSTM)
**Model serving:** ONNX Runtime · transformers.js · WebAssembly
**Deployment:** Hugging Face Spaces (static) · Hugging Face Hub
**Training:** Kaggle GPU (2x Tesla T4)

---

## Links

| Resource | |
|---|---|
| Live app | https://architath27-jobshield.static.hf.space |
| Model | https://huggingface.co/Architath27/jobshield-distilbert |
| Kaggle notebook | https://www.kaggle.com/code/architathakur/fake-job1-autorun |
| Dataset | https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction |

---

## Acknowledgements

- Dataset: **Shivam Bansal** — *Real / Fake Job Posting Prediction* on Kaggle.
- Base model: **DistilBERT** (`distilbert-base-uncased`) by Hugging Face.

---

## Author

**Archita Thakur** — B.Tech CSE (AI), IGDTUW
[GitHub](https://github.com/Architathakur) · [Hugging Face](https://huggingface.co/Architath27) · [Kaggle](https://www.kaggle.com/architathakur)

---

## License

Released under the [MIT License](LICENSE).

> **Disclaimer:** Predictions are guidance, not a guarantee. Always verify a suspicious job posting through independent, official channels before acting on it.
