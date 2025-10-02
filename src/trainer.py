import argparse
from typing import List, Any
import pandas as pd
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModel,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

# ------------------ ARGUMENTS ------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Hybrid multilabel classification with Transformers")
    parser.add_argument("--data_csv", type=str, required=True)
    parser.add_argument("--text_cols", nargs="+", type=str, default=["text"])
    parser.add_argument("--num_cols", nargs="*", type=str, default=[])
    parser.add_argument("--cat_cols", nargs="*", type=str, default=[])
    parser.add_argument("--labels_col", type=str, default="labels")
    parser.add_argument("--sep", type=str, default=";")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--use_fp16", action="store_true")
    return parser.parse_args()

# ------------------ LABELS ------------------
def get_list_as_array(cell: Any, sep: str) -> List[str]:
    if pd.isna(cell):
        return []
    s = str(cell).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            import json
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [x.strip() for x in s.split(sep) if x.strip()]


# ------------------ DATASET ------------------
class HybridDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, extra_features, labels=None):
        self.encodings = encodings
        self.extra_features = extra_features
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        if self.extra_features is not None:
            item["extra_features"] = torch.tensor(self.extra_features[idx], dtype=torch.float)
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item

    def __len__(self):
        return len(next(iter(self.encodings.values())))
    
    

# ------------------ MODEL ------------------
class HybridModel(nn.Module):
    def __init__(self, model_name, num_labels, num_extra_features):
        super().__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        hidden_size = self.transformer.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size + num_extra_features, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_labels)
        )

    def forward(self, input_ids=None, attention_mask=None, extra_features=None, labels=None):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]
        if extra_features is not None:
            pooled_output = torch.cat([pooled_output, extra_features], dim=1)
        logits = self.classifier(pooled_output)
        loss = None
        if labels is not None:
            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(logits, labels.float())
        return {"loss": loss, "logits": logits}
