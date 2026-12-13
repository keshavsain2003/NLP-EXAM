"""
PART C: fine-tuned transformer component, QUERY-INTENT CLASSIFIER

Same recipe as BertSentiment in bert.ipynb (section 10): a pretrained encoder + a small linear
head on the [CLS] vector, and ALL layers are trained for a few epochs.
Model: DistilBERT (66M parameters, 6 layers), about 40% smaller than BERT-base and runs on a laptop.

The trained classifier replaces rule_based_intent() in the router (src/retrieval.py).
"""

import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src import config

MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = config.ROOT / "models" / "intent_classifier"
INTENTS = ["exact", "semantic", "temporal", "relationship", "multi_hop"]
MAX_LEN = 48


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")          # Apple Silicon GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class IntentClassifierNet(nn.Module):
    def __init__(self, encoder, n_labels=len(INTENTS), dropout=0.1):
        super().__init__()
        self.encoder = encoder                                   # pretrained DistilBERT (all its attention layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.hidden_size, n_labels)

    def forward(self, ids, mask):
        cls = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]   # [CLS] vector
        return self.head(self.dropout(cls))


def encode(tokenizer, texts):
    enc = tokenizer(texts, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def train_intent_model(train_rows, val_rows, epochs=4, lr=5e-5, batch_size=16, seed=42, verbose=True):
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(seed); np.random.seed(seed)
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = IntentClassifierNet(AutoModel.from_pretrained(MODEL_NAME)).to(device)

    lab = {l: i for i, l in enumerate(INTENTS)}
    ids, mask = encode(tokenizer, [r["text"] for r in train_rows])
    y = torch.tensor([lab[r["intent"]] for r in train_rows])
    loader = DataLoader(TensorDataset(ids, mask, y), batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train(); t0 = time.time(); total = 0.0
        for b_ids, b_mask, b_y in loader:
            b_ids, b_mask, b_y = b_ids.to(device), b_mask.to(device), b_y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(b_ids, b_mask), b_y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(b_y)
        val_acc = accuracy(model, tokenizer, val_rows, device)
        history.append({"epoch": epoch, "train_loss": total / len(train_rows), "val_acc": val_acc, "seconds": time.time() - t0})
        if verbose:
            print(f"epoch {epoch}: train loss {total / len(train_rows):.4f}  val acc {val_acc:.3f}  ({time.time() - t0:.0f} s)")
    return model, tokenizer, history


@torch.no_grad()
def predict_proba(model, tokenizer, texts, device=None, batch_size=64):
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        ids, mask = encode(tokenizer, texts[i:i + batch_size])
        out.append(torch.softmax(model(ids.to(device), mask.to(device)), dim=-1).cpu().numpy())
    return np.vstack(out)


def accuracy(model, tokenizer, rows, device=None):
    p = predict_proba(model, tokenizer, [r["text"] for r in rows], device).argmax(1)
    return float(np.mean([INTENTS[i] == r["intent"] for i, r in zip(p, rows)]))


def save(model, tokenizer, history=None):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(MODEL_DIR / "encoder")
    tokenizer.save_pretrained(MODEL_DIR / "encoder")
    torch.save(model.head.state_dict(), MODEL_DIR / "head.pt")
    (MODEL_DIR / "info.json").write_text(json.dumps({"base_model": MODEL_NAME, "intents": INTENTS,
                                                      "max_len": MAX_LEN, "history": history or []}, indent=2))


class IntentClassifier:
    """Loads the fine-tuned model; callable as intent_fn(query) for the router."""

    def __init__(self, model_dir=MODEL_DIR):
        from transformers import AutoModel, AutoTokenizer
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir / "encoder")
        self.model = IntentClassifierNet(AutoModel.from_pretrained(model_dir / "encoder"))
        self.model.head.load_state_dict(torch.load(model_dir / "head.pt", map_location="cpu"))
        self.model.to(self.device).eval()

    def proba(self, query):
        return dict(zip(INTENTS, predict_proba(self.model, self.tokenizer, [query], self.device)[0].round(3).tolist()))

    def __call__(self, query):
        p = self.proba(query)
        return max(p, key=p.get)

    @staticmethod
    def available(model_dir=MODEL_DIR):
        return (model_dir / "head.pt").exists()


def load_router_intent_fn():
    """Fine-tuned classifier if trained, otherwise the rule-based fallback."""
    from src.retrieval import rule_based_intent
    if IntentClassifier.available():
        return IntentClassifier()
    return rule_based_intent
