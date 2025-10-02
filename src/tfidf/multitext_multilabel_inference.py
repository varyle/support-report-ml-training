import joblib
import pandas as pd

def decode_predictions(preds, mlb):
    """Transforme la sortie binaire en labels texte"""
    return [mlb.classes_[i] for i in range(len(preds)) if preds[i] == 1]

# =====================
# INFÉRENCE
# =====================
if __name__ == "__main__":
    
    model_output_path = "models/topic/model.pkl"
    mb_labels = "models/topic/mb_labels.pkl"
    
    # Charger le modèle et l'encodeur
    model = joblib.load(model_output_path)
    mlb = joblib.load(mb_labels)

    # Nouvelles données à prédire
    new_data = pd.DataFrame({
        "from": ["Mireille Kpokou <mireille.kpokou@2m2slimited.com>", "YAO N'CHO GERAUD WILFRIED <geraud.yao@gs2e.ci<mailto:geraud.yao@gs2e.ci>"],
        "sendTo": ["TRAZIE GOORE ERIC", "Valery Nzi <valery.nzi@2m2slimited.com<mailto:valery.nzi@2m2slimited.com>>"],
        "cc": ["manager@example.com", ""],
        "subject": ["Formation MSR", "Etats OT DT ne marche pas"],
        "date": ["2025-09-27", "2025-09-27"],
        "body": [
            "La formation a été effetuée avec succès.",
            "Les états OT DT ne fonctionnent pas depuis hier. Merci de votre aide."
        ]
    })

    text_cols = ["from", "sendTo", "cc", "subject", "date", "body"]

    # Préparer X (concaténation des colonnes texte)
    X_new = new_data[text_cols].agg(" ".join, axis=1)

    # Prédictions
    preds = model.predict(X_new)

    # Décoder
    for i, pred in enumerate(preds):
        labels = decode_predictions(pred, mlb)
        print(f"Texte {i+1} → Labels prédits : {labels}")
