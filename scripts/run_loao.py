# scripts/run_loao.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def main():
    data = pd.read_csv("data/dataset/train.csv")
    meta = pd.read_csv("data/metadata.csv")

    # Merge metadata safely
    data = data.merge(meta, on="book", suffixes=("", "_meta"))
    data = data.drop(columns=["label_meta"])

    results = []

    for author in data["author"].unique():
        test_mask = data["author"] == author
        train_mask = ~test_mask

        if test_mask.sum() < 50:
            continue

        X_train = data.loc[train_mask, "text"]
        y_train = data.loc[train_mask, "label"]
        X_test = data.loc[test_mask, "text"]
        y_test = data.loc[test_mask, "label"]

        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=5
        )

        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train_vec, y_train)

        preds = clf.predict(X_test_vec)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        results.append((author, acc, f1))
        print(f"{author:10s} | Acc: {acc:.3f} | F1: {f1:.3f}")

    print("\nSUMMARY")
    for r in results:
        print(r)

if __name__ == "__main__":
    main()
