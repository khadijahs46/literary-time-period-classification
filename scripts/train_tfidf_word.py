# scripts/train_tfidf_word.py
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def load_data(path):
    df = pd.read_csv(path)
    return df["text"], df["label"], df["book"]

def main():
    X_train, y_train, _ = load_data("data/dataset/train.csv")
    X_dev, y_dev, _ = load_data("data/dataset/dev.csv")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=20000
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_dev_vec = vectorizer.transform(X_dev)

    clf = LogisticRegression(
        max_iter=1000,
        n_jobs=1
    )

    clf.fit(X_train_vec, y_train)

    # Dev evaluation
    dev_preds = clf.predict(X_dev_vec)
    print("DEV RESULTS")
    print("Accuracy:", accuracy_score(y_dev, dev_preds))
    print("F1:", f1_score(y_dev, dev_preds, average="macro"))

    # Save model
    with open("models/tfidf_word.pkl", "wb") as f:
        pickle.dump((vectorizer, clf), f)

if __name__ == "__main__":
    main()
