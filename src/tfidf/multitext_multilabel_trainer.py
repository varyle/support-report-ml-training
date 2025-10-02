import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.pipeline import Pipeline
from sklearn.multiclass import OneVsRestClassifier

# =====================
# Fonction de preprocessing
# =====================
def preprocess_dataframe(df, text_cols, label_cols, sep=","):
    def to_list(x):
        if isinstance(x, list):
            return x
        if pd.isna(x) or str(x).strip() == "":
            return []
        return [lab.strip() for lab in str(x).split(sep)]

    # Nettoyage du texte
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str)

    # Fusion des labels
    df["__merged_labels__"] = df[label_cols].apply(
        lambda row: sum((to_list(val) for val in row), []), axis=1
    )

    # Supprimer lignes sans labels
    df = df[df["__merged_labels__"].map(len) > 0]

    return df

# =====================
# TRAINING
# =====================
if __name__ == "__main__":
    
    dataset_path = "data/labeled-pro-emails.csv"
    text_cols = ["from", "sendTo", "cc", "subject", "date", "body"]
    label_cols = ["project/topic", "topic details"]
    
    model_output_path = "models/topic/model.pkl"
    mb_labels = "models/topic/mb_labels.pkl"
    
    # Exemple de dataset
    df = pd.read_csv(dataset_path)

    print("=== Préprocessing ===")
    df = preprocess_dataframe(df, text_cols, label_cols)

    # Préparer X et y
    X = df[text_cols].agg(" ".join, axis=1) 
    y_raw = df["__merged_labels__"]

    # Encoder labels multilabel
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(y_raw)

    # Pipeline: TF-IDF + LogisticRegression
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", OneVsRestClassifier(LogisticRegression(max_iter=200)))
    ])

    print("=== Entraînement ===")
    model.fit(X, y)

    # Sauvegarde modèle et encodeur
    joblib.dump(model, model_output_path)
    joblib.dump(mlb, mb_labels)
    print("✅ Modèle et encodeur sauvegardés (model.pkl, mlb.pkl)")
