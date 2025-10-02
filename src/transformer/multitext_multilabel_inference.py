import torch
import pandas as pd
import joblib
from transformers import AutoTokenizer
from multitext_multilabel_trainer import MultiTextClassifier, text_cols, pretrained_model_name, model_output_path, mb_labels

threshold = 0.1
def decode_predictions(preds, mlb, threshold=threshold):
    results = []
    for prob in preds:
        labels = [mlb.classes_[i] for i,p in enumerate(prob) if p >= threshold]
        results.append(labels)
    return results

def get_device_info():
    #print("🔎 Vérification de l'environnement PyTorch...")
    #print("CUDA disponible :", torch.cuda.is_available())
    
    if torch.cuda.is_available():
        #print("Nombre de GPU dispo :", torch.cuda.device_count())
        #for i in range(torch.cuda.device_count()):
        #    print(f"  - GPU {i} : {torch.cuda.get_device_name(i)}")
        #print("Version CUDA (compilée avec PyTorch) :", torch.version.cuda)
        #print("Version cuDNN :", torch.backends.cudnn.version())
        device = torch.device("cuda")
    else:
        #print("⚠️ Aucun GPU trouvé, utilisation du CPU")
        device = torch.device("cpu")

    print("➡️ Active device :", device)
    return device


if __name__ == "__main__":
    
    # Charger modèle et encodeur
    mlb = joblib.load(mb_labels)
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name)
    device = get_device_info() # torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiTextClassifier(pretrained_model_name, num_labels=len(mlb.classes_), text_cols=text_cols).to(device)
    model.load_state_dict(torch.load(model_output_path, map_location=device))
    model.eval()

    # Nouvelles données
    new_data = pd.DataFrame({
        "from": ["Mireille Kpokou <mireille.kpokou@2m2slimited.com>", "YAO N'CHO GERAUD WILFRIED <geraud.yao@gs2e.ci<mailto:geraud.yao@gs2e.ci>"],
        "send to": ["TRAZIE GOORE ERIC", "Valery Nzi <valery.nzi@2m2slimited.com<mailto:valery.nzi@2m2slimited.com>>"],
        "cc": ["manager@example.com", ""],
        "subject": ["Formation Mise Sous Régime", "Dysfonctionnement des états"],
        "date": ["27/09/2025", "01/01/2025"],
        "body": [
            "La formation a été effetuée avec succès.",
            "Les états OT DT ne fonctionnent pas depuis hier. Merci de votre aide."
        ]
    })

    # Préparer batch
    encodings = {}
    for col in text_cols:
        tokens = tokenizer(list(new_data[col]), truncation=True, padding="max_length", max_length=128, return_tensors="pt")
        encodings[f"{col}_input_ids"] = tokens["input_ids"].to(device)
        encodings[f"{col}_attention_mask"] = tokens["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(**encodings)
        probs = torch.sigmoid(outputs["logits"]).cpu().numpy()

    predictions = decode_predictions(probs, mlb)
    for i, labels in enumerate(predictions):
        print(f"Texte {i+1} → Labels prédits : {labels}")
