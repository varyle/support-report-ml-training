import pandas as pd
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

from model_trainer import model_name, model_path, text_cols, test_dataset_path

output_path = f"data/{model_name}/test-predictions.csv"

# -----------------------
# 1. Load model
# -----------------------
def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device)
    model.eval()
    return model, tokenizer, device

# -----------------------
# 2. Generate text for one row
# -----------------------
def generate_text(row, model, tokenizer, device, text_columns, max_length=50):
    input_str = " ".join(str(row[col]) for col in text_columns if col in row and pd.notna(row[col]))
    if input_str.strip() == "":
        return ""
    inputs = tokenizer(input_str, return_tensors="pt", truncation=True, padding=True).to(device)
    outputs = model.generate(**inputs, max_length=max_length, num_beams=4, early_stopping=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -----------------------
# 3. Inference on CSV
# -----------------------
def inference_csv(csv_path, text_columns, model, tokenizer, device, output_path="predictions.csv", display_column="subject"):
    df = pd.read_csv(csv_path)

    # Supprimer les lignes où toutes les colonnes texte sont vides
    df = df.dropna(subset=text_columns, how='all')

    # Génération et affichage
    generated_texts = []
    for _, row in df.iterrows():
        gen_text = generate_text(row, model, tokenizer, device, text_columns)
        generated_texts.append(gen_text)
        display_value = row[display_column] if display_column in row else "N/A"
        print(f"{display_column}: {display_value} -> Generated Text: {gen_text}")

    df["generated_text"] = generated_texts

    # Sauvegarde dans CSV
    df.to_csv(output_path, index=False)
    print(f"\nPredictions saved to {output_path}")
    return df

# -----------------------
# 4. Exemple usage
# -----------------------
def main():

    model, tokenizer, device = load_model(model_path)
    #csv_path = "new_data.csv"       # fichier CSV à traiter
    #output_path = "predictions.csv" # fichier de sortie

    df_pred = inference_csv(test_dataset_path, text_cols, model, tokenizer, device, output_path, display_column="subject")
    print("\n--- Sample output ---")
    print(df_pred.head())

if __name__ == "__main__":
    main()
