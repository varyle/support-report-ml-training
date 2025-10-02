"""
Scripts complets pour classification multilabel hybride (texte + numériques + catégorielles)
- Entraînement : multilabel_transformer_classification.py
- Inférence : infer_hybrid.py

Usage entraînement:
python multilabel_transformer_classification.py \
  --data_csv data.csv --text_cols titre contenu --num_cols age score --cat_cols genre pays \
  --labels_col labels --model_name camembert-base --output_dir ./hybrid-multilabel

Usage inférence:
python infer_hybrid.py --input_json input.json --model_dir ./hybrid-multilabel
"""

# ================== ENTRAINEMENT ==================
# fichier : multilabel_transformer_classification.py

import argparse
import json
import os
from typing import List, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler, OneHotEncoder
from transformers import (
    AutoTokenizer,
    AutoModel,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
import joblib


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
def read_labels(cell: Any, sep: str) -> List[str]:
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


# ------------------ METRICS ------------------
def compute_metrics(pred):
    from sklearn.metrics import f1_score, precision_score, recall_score

    logits = pred.predictions
    labels = pred.label_ids
    probs = 1 / (1 + np.exp(-logits))
    y_pred = (probs >= compute_metrics.threshold).astype(int)
    y_true = labels.astype(int)

    metrics = {
        "precision_micro": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "recall_micro": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "f1_micro": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    return metrics


# ------------------ MAIN ------------------
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading data...")
    df = pd.read_csv(args.data_csv)

    print("Parsing labels...")
    df["_labels_list"] = df[args.labels_col].apply(lambda c: read_labels(c, args.sep))
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(df["_labels_list"])

    # Fusionner texte
    df["_text"] = df[args.text_cols].astype(str).agg(" ".join, axis=1)

    # Extra features
    extra = pd.DataFrame()
    ohe = None
    if args.num_cols:
        extra = pd.concat([extra, df[args.num_cols]], axis=1)
    if args.cat_cols:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        cat_features = ohe.fit_transform(df[args.cat_cols])
        cat_df = pd.DataFrame(cat_features, index=df.index, columns=ohe.get_feature_names_out(args.cat_cols))
        extra = pd.concat([extra, cat_df], axis=1)
    extra = extra.fillna(0)

    # Normaliser numériques
    if not extra.empty:
        scaler = StandardScaler()
        extra = pd.DataFrame(scaler.fit_transform(extra), index=df.index)
    else:
        scaler = None
        extra = pd.DataFrame(np.zeros((len(df), 0)))

    # split
    from sklearn.model_selection import train_test_split

    X_train_text, X_val_text, y_train, y_val, X_train_extra, X_val_extra = train_test_split(
        df["_text"].tolist(), Y, extra.values, test_size=0.2, random_state=args.seed
    )

    print("Tokenizer & Model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_enc = tokenizer(X_train_text, truncation=True, padding=True, max_length=args.max_length)
    val_enc = tokenizer(X_val_text, truncation=True, padding=True, max_length=args.max_length)

    train_dataset = HybridDataset(train_enc, X_train_extra, y_train)
    val_dataset = HybridDataset(val_enc, X_val_extra, y_val)

    model = HybridModel(args.model_name, num_labels=len(mlb.classes_), num_extra_features=X_train_extra.shape[1])

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1_micro",
        greater_is_better=True,
        fp16=args.use_fp16,
        save_total_limit=3,
        seed=args.seed,
    )

    compute_metrics.threshold = args.threshold

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("Training...")
    trainer.train()

    print("Evaluating...")
    eval_res = trainer.evaluate()
    print(eval_res)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "label_classes.json"), "w", encoding="utf-8") as f:
        json.dump(list(mlb.classes_), f, ensure_ascii=False, indent=2)

    # Sauvegarde des preprocessors
    if scaler is not None:
        joblib.dump(scaler, os.path.join(args.output_dir, "scaler.pkl"))
    if ohe is not None:
        joblib.dump(ohe, os.path.join(args.output_dir, "ohe.pkl"))

    print("Done. Model & artifacts saved to:", args.output_dir)


if __name__ == "__main__":
    main()


# ================== INFERENCE ==================
# fichier : infer_hybrid.py

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import joblib
from transformers import AutoTokenizer

from multilabel_transformer_classification import HybridModel


def parse_args():
    parser = argparse.ArgumentParser(description="Hybrid model inference")
    parser.add_argument("--input_json", type=str, required=True, help="Path to input JSON file")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to trained model directory")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def load_artifacts(model_dir):
    with open(os.path.join(model_dir, "label_classes.json"), "r", encoding="utf-8") as f:
        label_classes = json.load(f)
    scaler = None
    ohe = None
    if os.path.exists(os.path.join(model_dir, "scaler.pkl")):
        scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    if os.path.exists(os.path.join(model_dir, "ohe.pkl")):
        ohe = joblib.load(os.path.join(model_dir, "ohe.pkl"))
    return label_classes, scaler, ohe


def preprocess_input(data, text_cols, num_cols, cat_cols, ohe, scaler):
    # Texte
    text = " ".join(str(data.get(col, "")) for col in text_cols)

    # Numériques + catégorielles
    df = pd.DataFrame([data])
    extra = pd.DataFrame()
    if num_cols:
        extra = pd.concat([extra, df[num_cols]], axis=1)
    if cat_cols and ohe is not None:
        cat_features = ohe.transform(df[cat_cols])
        cat_df = pd.DataFrame(cat_features, columns=ohe.get_feature_names_out(cat_cols))
        extra = pd.concat([extra, cat_df], axis=1)
    extra = extra.fillna(0)

    if not extra.empty and scaler is not None:
        extra = pd.DataFrame(scaler.transform(extra))
    else:
        extra = pd.DataFrame(np.zeros((1, 0)))

    return text, extra.values


def main():
    args = parse_args()

    # Charger entrée
    with open(args.input_json, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    # Charger classes et preprocessors
    label_classes, scaler, ohe = load_artifacts(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    # Colonnes utilisées -> à personnaliser selon ton dataset
    text_cols = ["titre", "contenu"]
    num_cols = ["age", "score"]
    cat_cols = ["genre", "pays"]

    # Prétraitement
    text, extra = preprocess_input(input_data, text_cols, num_cols, cat_cols, ohe, scaler)
    inputs = tokenizer(text, truncation=True, padding=True, max_length=args.max_length, return_tensors="pt")
    inputs["extra_features"] = torch.tensor(extra, dtype=torch.float)

    # Recréer modèle
    num_labels = len(label_classes)
    num_extra_features = extra.shape[1]
    model = HybridModel("distilbert-base-uncased", num_labels=num_labels, num_extra_features=num_extra_features)
    state_dict = torch.load(os.path.join(args.model_dir, "pytorch_model.bin"), map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    # Inférence
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs["logits"].cpu().numpy()
        probs = 1 / (1 + np.exp(-logits))
        preds = (probs >= args.threshold).astype(int)

    # Résultats
    result = {
        "labels": [label_classes[i] for i, val in enumerate(preds[0]) if val == 1],
        "probabilities": {label_classes[i]: float(probs[0][i]) for i in range(len(label_classes))}
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
