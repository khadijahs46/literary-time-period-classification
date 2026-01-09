# scripts/evaluate_test.py
import pickle
import pandas as pd
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score

def load_data(path):
    df = pd.read_csv(path)
    return df["text"], df["label"], df["book"]

def majority_vote(preds):
    return Counter(preds).most_common(1)[0][0]

def main():
    # Load test data
    X_test, y_test, books = load_data("data/dataset/test.csv")

    # Load char n-gram model (trained with ngram_range=(3,5))
    with open("models/tfidf_char.pkl", "rb") as f:
        vectorizer, clf = pickle.load(f)

    X_test_vec = vectorizer.transform(X_test)
    preds = clf.predict(X_test_vec)

    print("PASSAGE-LEVEL TEST RESULTS (CHAR N-GRAMS)")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("F1:", f1_score(y_test, preds, average="macro"))

    # Book-level evaluation
    book_preds = {}
    book_gold = {}

    for pred, gold, book in zip(preds, y_test, books):
        book_preds.setdefault(book, []).append(pred)
        book_gold[book] = gold

    final_preds = []
    final_gold = []

    for book in book_preds:
        final_preds.append(majority_vote(book_preds[book]))
        final_gold.append(book_gold[book])

    print("\nBOOK-LEVEL TEST RESULTS (CHAR N-GRAMS)")
    print("Accuracy:", accuracy_score(final_gold, final_preds))
    print("F1:", f1_score(final_gold, final_preds, average="macro"))

if __name__ == "__main__":
    main()

