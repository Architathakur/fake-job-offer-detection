import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import re
from html.parser import HTMLParser

st.set_page_config(page_title="Fake Job Detector", layout="centered")

st.title("🔍 Fake Job Offer Detection AI")
st.write("Paste a job description to check if it's REAL or FAKE")

class MLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.strict = False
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
    except:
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
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
    model.to(device)
    return tokenizer, model, device

tokenizer, model, device = load_model()

user_input = st.text_area("Enter job description:", height=200)

if st.button("Check Job Posting", type="primary"):
    if user_input:
        cleaned = clean_text(user_input)
        encodings = tokenizer([cleaned], max_length=128, padding=True, truncation=True, return_tensors='pt')
        input_ids = encodings['input_ids'].to(device)
        attention_mask = encodings['attention_mask'].to(device)
        
        model.eval()
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(logits, dim=1).item()
            confidence = probs[0][pred].item() * 100
        
        if pred == 1:
            st.error(f"FAKE JOB DETECTED!")
            st.metric("Confidence", f"{confidence:.1f}%")
        else:
            st.success(f"REAL JOB")
            st.metric("Confidence", f"{confidence:.1f}%")
    else:
        st.warning("Please enter a job description!")