from datetime import datetime
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration, MT5ForConditionalGeneration, MT5Tokenizer
from sklearn.model_selection import train_test_split
from tqdm import tqdm

model_name = "text_to_text_supervised_learning"
pt_model_name = "plguillou/t5-base-fr-sum-cnndm"

dataset_path = "data/labeled-pro-emails.csv"
text_cols = ["company", "subject", "body"]
target_col = "title"

batch_size = 5
epochs = 20
max_input_len = 400
max_target_len = 200
learning_rate = 5e-5

model_path = f"./models/topic/{model_name}/"

test_dataset_path = f"./data/{model_name}/test.csv"

_TEST_PERCENT = 0.1
_VAL_PERCENT = 0.1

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


# -----------------------
# 1. Load & clean dataset
# -----------------------
def load_dataset(csv_path):
    df = pd.read_csv(csv_path)
    
    return df

def preprocess_data(df, text_columns, target_column):  
    df[target_column] = df[target_column].astype(str)
    df = df[df[target_column].str.strip() != ""]
    
    df["input_text"] = df[text_columns].fillna("").agg(" ".join, axis=1)
    return df
# -----------------------
# 2. PyTorch Dataset
# -----------------------
class Text2TextDataset(Dataset):
    def __init__(self, dataframe, tokenizer, target_column, max_input_len, max_target_len):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len
        self.target_column = target_column

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        inputs = self.tokenizer(row["input_text"], max_length=self.max_input_len,
                                truncation=True, padding="max_length", return_tensors="pt")
        labels = self.tokenizer(row[self.target_column], max_length=self.max_target_len,
                                truncation=True, padding="max_length", return_tensors="pt")
        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "labels": labels["input_ids"].squeeze()
        }

# -----------------------
# 3. Training loop
# -----------------------
def train(model, train_loader, val_loader, device, epochs=3, lr=5e-5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    start_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"Début de l'entraînement : {start_time.strftime('%d/%m/%Y %H:%M:%S')}")
    print(f"{'='*60}\n")
    
    for epoch in range(epochs):
        
        epoch_start_time = datetime.now()
        #print(f"Epoch {epoch+1}/{epochs} - Début : {epoch_start_time.strftime('%d/%m/%Y %H:%M:%S')}")
        
        # Training
        model.train()
        total_loss = 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            train_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss/(train_pbar.n+1):.4f}'
            })
        
        #avg_train_loss = total_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Valid]")
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item()
                
                val_pbar.set_postfix({
                    'loss': f'{outputs.loss.item():.4f}',
                    'avg_loss': f'{val_loss/(val_pbar.n+1):.4f}'
                })
                
        #avg_val_loss = val_loss / len(val_loader)
        
        #epoch_end_time = datetime.now()
        #epoch_duration = epoch_end_time - epoch_start_time
        #print(f"Epoch {epoch+1}/{epochs} - Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_val_loss:.4f}")
        #print(f"Epoch {epoch+1}/{epochs} - Durée : {str(epoch_duration).split('.')[0]} | Fin : {epoch_end_time.strftime('%H:%M:%S')}\n")
        
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"{'='*60}")
    print(f"Fin de l'entraînement : {end_time.strftime('%d/%m/%Y %H:%M:%S')}")
    print(f"Durée totale : {str(duration).split('.')[0]}")
    print(f"{'='*60}\n")

# -----------------------
# 4. Save model
# -----------------------
def save_model(model, tokenizer, path):
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"Model saved to {path}")

# -----------------------
# 5. Main
# -----------------------
def main():
   
    device = get_device_info()

    # Load data
    df = load_dataset(dataset_path)
    
    df = preprocess_data(df, text_cols, target_col)
    train_val_df, test_df = train_test_split(df, test_size=_TEST_PERCENT, random_state=42)
    train_df, val_df = train_test_split(train_val_df, test_size=_VAL_PERCENT, random_state=42)
    
    test_df.to_csv(test_dataset_path, index=False)
    
    print(f"\n{'='*60}")
    print(f"INFORMATIONS SUR LES DATASETS")
    print(f"{'='*60}")
    print(f"Dataset total          : {len(df):,} lignes")
    print(f"Dataset d'entraînement : {len(train_df):,} lignes ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Dataset de validation  : {len(val_df):,} lignes ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Dataset de test        : {len(test_df):,} lignes ({len(test_df)/len(df)*100:.1f}%)")
    print(f"{'='*60}\n")

    # Tokenizer and model
    
    tokenizer = T5Tokenizer.from_pretrained(pt_model_name, legacy=False)
    model = T5ForConditionalGeneration.from_pretrained(pt_model_name).to(device)

    # DataLoaders
    train_loader = DataLoader(Text2TextDataset(train_df, tokenizer, target_col, max_input_len, max_target_len),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Text2TextDataset(val_df, tokenizer, target_col, max_input_len, max_target_len),
                            batch_size=batch_size)

    # Train
    train(model, train_loader, val_loader, device, epochs, learning_rate)

    # Save
    save_model(model, tokenizer, model_path)

if __name__ == "__main__":
    main()
    
    
