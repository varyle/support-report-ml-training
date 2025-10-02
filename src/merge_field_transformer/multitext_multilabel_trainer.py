import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.preprocessing import MultiLabelBinarizer
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
import time

text_cols = ["from", "send to", "cc", "subject", "date", "body"]
label_cols = ["project/topic", "topic details"]

model_output_path = "models/topic/merge_field_transformer/model.pt"
mb_labels = "models/topic/merge_field_transformer/mb_labels.pkl"

pretrained_model_name = "distilbert-base-uncased"

max_length = 256

dataset_path = "data/labeled-pro-emails.csv"
test_dataset_path = "data/merge_field_transformer/labeled-pro-emails-test.csv"

batch_size = 8
epochs = 10
learning_rate = 2e-5

#pretrained_model_name = "cmarkea/distilcamembert-base"

def get_device_info():
    print("🔎 PyTorch environnement checking...")
    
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


# ========================
# 1. Preprocessing function
# ========================
def preprocess_data(csv_file, text_cols, label_cols):
    """
    Load dataset, clean missing labels, and fit MultiLabelBinarizer.
    Returns train/test DataFrames and the fitted mlb.
    """
    df = pd.read_csv(csv_file)
    
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Drop rows with missing labels
    df = df.dropna(subset=label_cols)

    # Convert labels to string (for consistency)
    for col in label_cols:
        df[col] = df[col].astype(str)

    # Ensure multilabel lists (ignore empty strings)
    y = df[label_cols].values.tolist()
    y = [[label for label in row if label.strip() != ""] for row in y]

    mlb = MultiLabelBinarizer()
    mlb.fit(y)

    # Save mlb for inference
    with open(mb_labels, "wb") as f:
        pickle.dump(mlb, f)

    # Train/test split
    train_df, val_df0 = train_test_split(df, test_size=0.2, random_state=42)
    
    val_df, test_df = train_test_split(val_df0, test_size=0.5, random_state=42)  # smaller validation set if needed

    test_df.to_csv(test_dataset_path, index=False)
    
    return train_df, val_df, mlb


# ========================
# 2. Custom Dataset
# ========================
class MultiTextDataset(Dataset):
    """
    Dataset for supervised multilabel classification with multiple text fields.
    Each column is tokenized separately.
    """
    def __init__(self, df, text_cols, label_cols, tokenizer, mlb, max_length=128):
        self.df = df
        self.text_cols = text_cols
        self.label_cols = label_cols
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labels = mlb.transform(df[label_cols].fillna("").values.tolist())

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        inputs = {}
        for col in self.text_cols:
            enc = self.tokenizer(
                str(row[col]),
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )
            inputs[col] = {k: v.squeeze(0) for k, v in enc.items()}

        return inputs, torch.tensor(self.labels[idx], dtype=torch.float)


# ========================
# 3. Model
# ========================
class MultiInputTransformer(nn.Module):
    """
    Transformer-based model that processes each text column separately,
    concatenates embeddings, and applies a classifier.
    """
    def __init__(self, model_name, text_cols, num_labels, dropout=0.2):
        super(MultiInputTransformer, self).__init__()
        self.text_cols = text_cols
        self.encoders = nn.ModuleDict({
            col: AutoModel.from_pretrained(model_name) for col in text_cols
        })
        hidden_size = self.encoders[text_cols[0]].config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * len(text_cols), 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels)
        )

    def forward(self, inputs):
        embeddings = []
        for col in self.text_cols:
            out = self.encoders[col](**inputs[col]).last_hidden_state[:, 0, :]  # CLS token
            embeddings.append(out)
        concat = torch.cat(embeddings, dim=1)
        return self.classifier(concat)


# ========================
# 4. Training function
# ========================
def train_model(csv_file, text_cols, label_cols, model_name="distilbert-base-uncased", max_length=256, batch_size=8, epochs=3, lr=2e-5):
    # Preprocess data
    train_df, val_df, mlb = preprocess_data(csv_file, text_cols, label_cols)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    #tokenizer.save_pretrained("tokenizer/")

    # Datasets
    train_dataset = MultiTextDataset(train_df, text_cols, label_cols, tokenizer, mlb, max_length)
    val_dataset = MultiTextDataset(val_df, text_cols, label_cols, tokenizer, mlb, max_length)

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Device
    device = get_device_info() # torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model
    model = MultiInputTransformer(model_name, text_cols, num_labels=len(mlb.classes_))
    model.to(device)

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=int(0.1 * total_steps), 
        num_training_steps=total_steps
    )

    # Loss
    criterion = nn.BCEWithLogitsLoss()

    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        start_time = time.time()
        
        #loop = tqdm(train_loader)
        for inputs, labels in train_loader:
            inputs = {col: {k: v.to(device) for k, v in inputs[col].items()} for col in text_cols}
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            #loop.set_description(f"Epoch {epoch+1}")
            #loop.set_postfix(loss=loss.item())

        avg_train_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = {col: {k: v.to(device) for k, v in inputs[col].items()} for col in text_cols}
                labels = labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)
        
        end_time = time.time()
        epoch_duration = end_time - start_time
        
        minutes = int(epoch_duration // 60)
        seconds = int(epoch_duration % 60)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}  | Duration: {minutes}m{seconds}s")

    # Save model
    torch.save(model.state_dict(), model_output_path)

    print("✅ Training finished. Model, tokenizer, and mlb saved.")


# ========================
# 5. Example usage
# ========================
if __name__ == "__main__":
   

    train_model(
        csv_file=dataset_path,
        text_cols=text_cols,
        label_cols=label_cols,
        model_name=pretrained_model_name,
        max_length=max_length,
        batch_size=batch_size,
        epochs=epochs,
        lr=learning_rate
    )
