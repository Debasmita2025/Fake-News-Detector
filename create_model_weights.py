import torch
from model.bert_lstm_model import BertLSTMClassifier

# Create model with same structure as bert_lstm_model.py
model = BertLSTMClassifier(hidden_dim=128, num_classes=2)

# Save dummy weights to 'bert_lstm_model.pth'
torch.save(model.state_dict(), "bert_lstm_model.pth")

print("✅ Model weights successfully saved to 'bert_lstm_model.pth'")
