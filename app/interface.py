import streamlit as st
import torch
from transformers import BertTokenizer
from model.bert_lstm_model import BertLSTMClassifier

# --- Page Config ---
st.set_page_config(page_title="Fake News Detector 📰", page_icon="🧠", layout="centered")

# --- Custom CSS Styling ---
st.markdown("""
    <style>
    .main {
        background: linear-gradient(to right, #dfe9f3, #ffffff);
        padding: 2rem;
        border-radius: 15px;
    }
    .stTextArea textarea {
        background-color: #f8f9fa;
        border-radius: 10px;
    }
    .title {
        font-size: 2.2rem;
        text-align: center;
        color: #1a237e;
        font-weight: bold;
    }
    .subtitle {
        font-size: 1.1rem;
        text-align: center;
        color: #424242;
        margin-bottom: 20px;
    }
    .result {
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
        padding: 10px;
        border-radius: 10px;
    }
    .real {
        background-color: #c8e6c9;
        color: #1b5e20;
    }
    .fake {
        background-color: #ffcdd2;
        color: #b71c1c;
    }
    </style>
""", unsafe_allow_html=True)

# --- Title and Description ---
st.markdown('<div class="main">', unsafe_allow_html=True)
st.markdown('<p class="title">📰 Fake News Detection System</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Detect whether a news headline or article is Real or Fake using BERT + LSTM</p>', unsafe_allow_html=True)

# --- Sidebar Info ---
st.sidebar.header("ℹ️ About Project")
st.sidebar.write("""
This project uses **BERT (Transformer model)** combined with an **LSTM layer**  
to classify news as **real or fake**.  
Developed with ❤️ using *PyTorch* and *Streamlit*.
""")

st.sidebar.markdown("---")
st.sidebar.write("👩‍💻 **Developer:** Debasmita Sarkar")
st.sidebar.write("📆 Project: Fake News Detection")

# --- Model Setup ---
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertLSTMClassifier()
model.load_state_dict(torch.load("bert_lstm_model.pth", map_location='cpu'))
model.eval()

# --- Input Area ---
user_input = st.text_area("🗞️ Enter a news headline or short article:", height=150)

if st.button("🔍 Analyze"):
    if user_input.strip():
        encoding = tokenizer(user_input, return_tensors='pt', truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = model(encoding['input_ids'], encoding['attention_mask'])
            pred = torch.argmax(outputs, dim=1).item()
        if pred == 0:
            st.markdown('<div class="result real">✅ This looks like Real News</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result fake">🚨 This might be Fake News</div>', unsafe_allow_html=True)
    else:
        st.warning("Please enter some text before analyzing!")

st.markdown("</div>", unsafe_allow_html=True)
