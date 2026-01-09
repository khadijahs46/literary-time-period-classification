# scripts/train_embeddings.py
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def load_data(path):
    df = pd.read_csv(path)
    return df["text"].tolist(), df["label"].tolist()

def main():
    print("Loading data...")
    X_train, y_train = load_data("data/dataset/train.csv")
    X_dev, y_dev = load_data("data/dataset/dev.csv")

    print("Loading sentence embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Encoding training passages...")
    X_train_emb = model.encode(
        X_train,
        batch_size=32,
        show_progress_bar=True
    )

    print("Encoding dev passages...")
    X_dev_emb = model.encode(
        X_dev,
        batch_size=32,
        show_progress_bar=True
    )

    clf = LogisticRegression(
        max_iter=1000
    )

    clf.fit(X_train_emb, y_train)

    dev_preds = clf.predict(X_dev_emb)
    print("\nDEV RESULTS (SENTENCE EMBEDDINGS)")
    print("Accuracy:", accuracy_score(y_dev, dev_preds))
    print("F1:", f1_score(y_dev, dev_preds, average="macro"))

    with open("models/embeddings.pkl", "wb") as f:
        pickle.dump((model, clf), f)

if __name__ == "__main__":
    main()
