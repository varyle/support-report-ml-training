import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from torch.optim import AdamW
from sklearn.preprocessing import MultiLabelBinarizer
import joblib
from tqdm import tqdm


text_cols = ["from", "send to", "cc", "subject", "date", "body"]
label_cols = ["project/topic", "topic details"]

model_output_path = "models/topic/transformer/model.pt"
mb_labels = "models/topic/transformer/mb_labels.pkl"

pretrained_model_name = "distilbert-base-uncased"
#pretrained_model_name = "camembert-base"

def get_device_info():
    print("🔎 PyTorch environnement checking...")
    print("CUDA available :", torch.cuda.is_available())
    
    if torch.cuda.is_available():
        print("Number of GPU :", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"  - GPU {i} : {torch.cuda.get_device_name(i)}")
        print("CUDA Version CUDA (compiled with PyTorch) :", torch.version.cuda)
        print("CuDNN Version:", torch.backends.cudnn.version())
        device = torch.device("cuda")
    else:
        print("⚠️ No GPU found")
        device = torch.device("cpu")

    print("➡️ Active device :", device)
    return device


# =============================
# 1. Full prepocessing
# =============================
def preprocess_dataframe(df, text_cols, label_cols, sep=","):
    """
    Nettoie les textes et fusionne les labels multi-colonnes en multilabel.
    """
    df = df.copy()

    # Nettoyage texte
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str).str.strip()
 
    # Fusion des labels
    def to_list(x):
        if isinstance(x, list):
            return x
        if pd.isna(x) or str(x).strip() == "":
            return []
        return [lab.strip() for lab in str(x).split(sep)]

    df["__merged_labels__"] = df[label_cols].apply(
        lambda row: sum((to_list(val) for val in row), []), axis=1
    )

    # Supprimer lignes sans label
    df = df[df["__merged_labels__"].map(len) > 0]

    return df

# =============================
# 2. Dataset multi-text
# =============================
class MultiTextDataset(Dataset):
    def __init__(self, df, text_cols, tokenizer, mlb, max_len=128):
        self.df = df
        self.text_cols = text_cols
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.labels = mlb.transform(df["__merged_labels__"])
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        encodings = {}
        for col in self.text_cols:
            tokens = self.tokenizer(
                str(row[col]),
                truncation=True,
                padding="max_length",
                max_length=self.max_len,
                return_tensors="pt"
            )
            encodings[f"{col}_input_ids"] = tokens["input_ids"].squeeze(0)
            encodings[f"{col}_attention_mask"] = tokens["attention_mask"].squeeze(0)
        labels = torch.tensor(self.labels[idx], dtype=torch.float)
        encodings["labels"] = labels
        return encodings

# =============================
# 3. Modèle Transformer multi-text
# =============================
class MultiTextClassifier(nn.Module):
    def __init__(self, model_name, num_labels, text_cols):
        super().__init__()
        self.text_cols = text_cols
        self.encoders = nn.ModuleDict({
            col: AutoModel.from_pretrained(model_name)
            for col in text_cols
        })
        hidden_size = list(self.encoders.values())[0].config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * len(text_cols), 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_labels)
        )
        
    def forward(self, **inputs):
        pooled_outputs = []
        for col in self.text_cols:
            out = self.encoders[col](
                input_ids=inputs[f"{col}_input_ids"],
                attention_mask=inputs[f"{col}_attention_mask"]
            )
            pooled_outputs.append(out.last_hidden_state[:,0])
        concat = torch.cat(pooled_outputs, dim=1)
        logits = self.classifier(concat)
        loss = None
        if "labels" in inputs:
            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(logits, inputs["labels"])
        return {"loss": loss, "logits": logits}

# =============================
# 4. Entraînement complet
# =============================
if __name__ == "__main__":
    dataset_path = "data/labeled-pro-emails.csv"

    # Training parameters
    batch_size = 40 # ajuster selon la mémoire GPU
    epochs = 40
    
    # Charger dataset
    df = pd.read_csv(dataset_path)  # mettre le vrai chemin
    

    print("=== Preprocessing ===")
    df = preprocess_dataframe(df, text_cols, label_cols)

    # MultiLabelBinarizer
    mlb = MultiLabelBinarizer()
    mlb.fit(df["__merged_labels__"])

    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name)
    dataset = MultiTextDataset(df, text_cols, tokenizer, mlb)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = get_device_info() # torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTextClassifier(pretrained_model_name, num_labels=len(mlb.classes_), text_cols=text_cols).to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)

    print("=== Training ===")
    model.train()
    for epoch in range(epochs):
        loop = tqdm(loader)
        for batch in loop:
            optimizer.zero_grad()
            batch = {k:v.to(device) for k,v in batch.items()}
            outputs = model(**batch)
            loss = outputs["loss"]
            loss.backward()
            optimizer.step()
            loop.set_description(f"Epoch {epoch+1}")
            loop.set_postfix(loss=loss.item())

    # Backup
    torch.save(model.state_dict(), model_output_path)
    joblib.dump(mlb, mb_labels)
    print("✅ Model backup done.")
