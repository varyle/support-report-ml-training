import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import pickle
import pandas as pd
import numpy as np

from multitext_multilabel_trainer import MultiInputTransformer, text_cols, pretrained_model_name, model_output_path, mb_labels, test_dataset_path, max_length


# ========================
# 2. Load resources
# ========================
def load_resources(model_path, mb_labels_path, pretrained_model_name, text_cols):
    # Load tokenizer
    # tokenizer = AutoTokenizer.from_pretrained("tokenizer/")
# ========================
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name)
    # Load label binarizer
    with open(mb_labels, "rb") as f:
        mlb = pickle.load(f)

    # Load model
    model = MultiInputTransformer(pretrained_model_name, text_cols, num_labels=len(mlb.classes_))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    return tokenizer, mlb, model


# ========================
# 3. Preprocess a single row
# ========================
def preprocess_texts(row, tokenizer, text_cols, max_length=256):
    inputs = {}
    for col in text_cols:
        enc = tokenizer(
            str(row[col]),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        inputs[col] = {k: v for k, v in enc.items()}
    return inputs


# ========================
# 4. Prediction
# ========================
def predict(df, text_cols, model_path, mb_labels_path, id_col, pretrained_model_name="distilbert-base-uncased", max_length=256, threshold=0.5):
    tokenizer, mlb, model = load_resources(model_path, mb_labels_path, pretrained_model_name, text_cols)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    all_preds = []

    with torch.no_grad():
        for _, row in df.iterrows():
            # Tokenization
            inputs = preprocess_texts(row, tokenizer, text_cols, max_length)
            inputs = {col: {k: v.to(device) for k, v in inputs[col].items()} for col in text_cols}

            # Forward pass
            outputs = model(inputs)
            probs = torch.sigmoid(outputs).cpu().numpy()   # keep shape (1, num_labels)

            # Threshold & convert to labels
            preds = (probs >= threshold).astype(int)
            labels = mlb.inverse_transform(preds)[0]

            # Append as a dict with the id_col value
            all_preds.append({id_col: row[id_col], "predicted_labels": labels})

    return all_preds



# ========================
# 5. Example usage
# ========================
if __name__ == "__main__":

    # Load some test data
    test_df = pd.read_csv(test_dataset_path)  # file must have the same text columns

    # Run prediction
    predictions = predict(test_df, text_cols, model_output_path, mb_labels, "subject", pretrained_model_name, max_length, threshold=0.4)

    for preds in predictions:
        print(f"{preds['subject']} → Predicted labels: {preds['predicted_labels']}")
