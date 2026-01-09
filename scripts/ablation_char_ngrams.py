# scripts/ablation_char_ngrams.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def load_data(path):
    df = pd.read_csv(path)
    return df["text"], df["label"]

def run_experiment(ngram_range):
    X_train, y_train = load_data("data/dataset/train.csv")
    X_dev, y_dev = load_data("data/dataset/dev.csv")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        min_df=5
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_dev_vec = vectorizer.transform(X_dev)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_vec, y_train)

    preds = clf.predict(X_dev_vec)
    acc = accuracy_score(y_dev, preds)
    f1 = f1_score(y_dev, preds, average="macro")

    return acc, f1

def main():
    ranges = [(2,4), (3,5), (4,6), (5,7)]

    print("CHAR N-GRAM ABLATION (DEV SET)")
    for r in ranges:
        acc, f1 = run_experiment(r)
        print(f"n={r}: Acc={acc:.3f}, F1={f1:.3f}")

if __name__ == "__main__":
    main()
