from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import torch
from transformers import BertTokenizer
import os
from app.model.bert_lstm_model import BertLSTMClassifier
import re

def preprocess_text(text: str) -> str:
    """
    Clean the text to match training preprocessing:
    - Lowercase
    - Remove extra spaces
    - Remove special characters except basic punctuation
    """
    text = text.lower().strip()                      # lowercase & strip spaces
    text = re.sub(r"\s+", " ", text)                # replace multiple spaces with single space
    text = re.sub(r"[^a-z0-9,.!? ]", "", text)      # keep letters, numbers, and punctuation
    return text

app = FastAPI(title="Fake News Detection API")

# Mount folders
BASE_DIR = os.path.dirname(__file__)
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Load model + tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertLSTMClassifier()

# Path to your model file
# Option 1: inside app/
# model_path = os.path.join(BASE_DIR, "bert_lstm_model.pth")

# Option 2: outside app/ (adjust according to your structure)
model_path = os.path.join(os.path.dirname(BASE_DIR), "bert_lstm_model.pth")

if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    print(f"✅ Loaded model weights from {model_path}")
else:
    print(f"⚠️ No trained model found at {model_path}, using untrained model.")

model.eval()

# Define request body
class TextInput(BaseModel):
    text: str

# Home route
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Prediction route
@app.post("/predict")
async def predict(input_data: TextInput):
    text = preprocess_text(input_data.text)
    encoding = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(encoding["input_ids"], encoding["attention_mask"])
        pred = torch.argmax(outputs, dim=1).item()
    label = "Fake News" if pred == 1 else "Real News"
    return JSONResponse(content={"prediction": label})
