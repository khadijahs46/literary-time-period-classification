# scripts/prepare_corpus.py
import os
import csv

CHUNK_SIZE = 400  # whitespace tokens

def chunk_text(text, chunk_size):
    tokens = text.split()
    for i in range(0, len(tokens), chunk_size):
        chunk = tokens[i:i+chunk_size]
        if len(chunk) >= chunk_size // 2:
            yield " ".join(chunk)

def process_split(split_file, out_csv):
    rows = []

    with open(split_file, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue  # skip empty lines

            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Bad line {line_num} in {split_file}: {line!r}"
                )

            path, label = parts
            book = os.path.basename(path)

            with open(path, "r", encoding="utf-8") as txt:
                text = txt.read()

            for passage in chunk_text(text, CHUNK_SIZE):
                rows.append([passage, label, book])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label", "book"])
        writer.writerows(rows)


    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label", "book"])
        writer.writerows(rows)

if __name__ == "__main__":
    process_split("data/splits/train.txt", "data/dataset/train.csv")
    process_split("data/splits/dev.txt", "data/dataset/dev.csv")
    process_split("data/splits/test.txt", "data/dataset/test.csv")
