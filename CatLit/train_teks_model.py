import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW

# PATHS
DATA_PATH = "src/modul6/dataset/teks.csv"
MODEL_OUTPUT = "src/modul6/model/text_model.pkl"

# LOAD DATA
df = pd.read_csv(DATA_PATH)
df["cleaned_review"] = df["cleaned_review"].astype(str)

encoder = LabelEncoder()
df["label"] = encoder.fit_transform(df["sentiments"])

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["cleaned_review"], df["label"], test_size=0.2, random_state=42
)

# TOKENIZER
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
MAX_LEN = 128

def encode_batch(text_list):
    return tokenizer(
        list(text_list),
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt"
    )

# DATASET CLASS
class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels.iloc[idx])
        return item
    
    def __len__(self):
        return len(self.labels)

train_enc = encode_batch(train_texts)
test_enc = encode_batch(test_texts)

train_dataset = TextDataset(train_enc, train_labels)
test_dataset = TextDataset(test_enc, test_labels)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# MODEL BERT
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=len(encoder.classes_)
)
model.to(device) # pyright: ignore[reportArgumentType]

optimizer = AdamW(model.parameters(), lr=2e-5)

# TRAINING LOOP (SIMPLE)
EPOCHS = 5
model.train()

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    total_loss = 0

    for batch in train_loader:
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Training Loss: {total_loss/len(train_loader):.4f}")

# EVALUATION
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        preds = torch.argmax(outputs.logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch["labels"].numpy())

acc = accuracy_score(all_labels, all_preds)
print(f"\nTest Accuracy: {acc:.4f}")

# SAVE MODEL + TOKENIZER + ENCODER (PKL)
bundle = {
    "model_state_dict": model.state_dict(),
    "tokenizer": tokenizer,
    "encoder": encoder,
    "num_labels": len(encoder.classes_)
}

os.makedirs(os.path.dirname(MODEL_OUTPUT), exist_ok=True)
with open(MODEL_OUTPUT, "wb") as f:
    pickle.dump(bundle, f)

print(f"\nModel berhasil disimpan ke → {MODEL_OUTPUT}")