import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import re
import json
from pathlib import Path
from html.parser import HTMLParser
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fake Job Detector", layout="centered")

MODEL_DIR = Path("model")
METRICS_PATH = Path("model_metrics.json")
MAX_LENGTH = 256
EXPECTED_MODELS = {"Logistic Regression", "LSTM", "DistilBERT"}

class MLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.fed = []
    def handle_data(self, d):
        self.fed.append(d)
    def get_data(self):
        return ''.join(self.fed)

def strip_html(html):
    s = MLStripper()
    try:
        s.feed(html)
        return s.get_data()
    except Exception:
        return html

def clean_text(text):
    text = str(text)
    text = strip_html(text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    required_files = ["config.json"]
    has_weights = (MODEL_DIR / "model.safetensors").exists() or (MODEL_DIR / "pytorch_model.bin").exists()
    missing = [name for name in required_files if not (MODEL_DIR / name).exists()]
    if missing or not has_weights:
        raise FileNotFoundError("Trained model not found — run train.py first")

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()
    return tokenizer, model, device

def predict_job_posting(text, tokenizer, model, device):
    cleaned = clean_text(text)
    if len(cleaned.split()) < 8:
        raise ValueError("Please enter a longer job posting before checking.")

    encodings = tokenizer(
        [cleaned],
        max_length=MAX_LENGTH,
        padding=True,
        truncation=True,
        return_tensors='pt',
    )
    input_ids = encodings['input_ids'].to(device)
    attention_mask = encodings['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(logits, dim=1).item()
        confidence = probs[0][pred].item() * 100
        fake_probability = probs[0][1].item() * 100

    return pred, confidence, fake_probability

def load_metrics():
    if not METRICS_PATH.exists():
        return None
    with METRICS_PATH.open() as metrics_file:
        metrics = json.load(metrics_file)
    rows = []
    for model_name, values in metrics.get("models", {}).items():
        rows.append(
            {
                "Model": model_name,
                "Accuracy": values["accuracy"],
                "F1-Score": values["f1_score"],
            }
        )
    return pd.DataFrame(rows)

st.title("Fake Job Offer Detection AI")

detector_tab, comparison_tab = st.tabs(["Detector", "Model comparison"])

with detector_tab:
    st.write("Paste a job description to check if it's real or fake.")
    try:
        tokenizer, model, device = load_model()
        st.caption(f"Loaded fine-tuned model from {MODEL_DIR}/ on {device}.")
    except Exception as exc:
        st.error(str(exc))
        tokenizer = model = device = None

    user_input = st.text_area("Enter job description:", height=220)

    if st.button("Check Job Posting", type="primary", disabled=model is None):
        if not user_input.strip():
            st.warning("Please enter a job description.")
        else:
            try:
                pred, confidence, fake_probability = predict_job_posting(user_input, tokenizer, model, device)
                if pred == 1:
                    st.error("FAKE JOB DETECTED")
                else:
                    st.success("REAL JOB")
                st.metric("Prediction confidence", f"{confidence:.1f}%")
                st.metric("Fake probability", f"{fake_probability:.1f}%")
            except ValueError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Unable to score this posting: {exc}")

with comparison_tab:
    metrics_df = load_metrics()
    if metrics_df is None or metrics_df.empty:
        st.error("Model comparison metrics not found — run train.py first.")
    else:
        missing_models = EXPECTED_MODELS - set(metrics_df["Model"])
        if missing_models:
            st.warning(f"Missing comparison metrics for: {', '.join(sorted(missing_models))}.")
        display_df = metrics_df.copy()
        display_df["Accuracy"] = (display_df["Accuracy"] * 100).map("{:.2f}%".format)
        display_df["F1-Score"] = (display_df["F1-Score"] * 100).map("{:.2f}%".format)
        st.dataframe(display_df, hide_index=True, use_container_width=True)

        chart_df = metrics_df.set_index("Model")[["Accuracy", "F1-Score"]]
        fig, ax = plt.subplots(figsize=(8, 4))
        chart_df.plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.set_xlabel("")
        ax.legend(loc="lower right")
        fig.tight_layout()
        st.pyplot(fig)
