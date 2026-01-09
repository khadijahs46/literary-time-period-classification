CSCI 4541 Final Project
Pre-1900 vs Post-1900 British Literary Text Classification
Student: Khadijah Syed
Course: CSCI 4541 Natural Language Processing
Semester: Fall 2025
Project Overview
This project studies whether British literary texts can be classified as pre-1900 or post-1900 based on writing 
style. The project builds on Homework 4, which I also implemented, but significantly expands it by using a larger 
corpus, passage-level modeling, multiple feature representations, and more rigorous evaluation.
Instead of treating each book as a single document, this project splits books into passages and trains classifiers
 on thousands of examples. The goal is to better understand stylistic differences across time periods and to test 
 whether models generalize across authors rather than memorizing individual writing styles.

finalProject/
├── data/
│   ├── raw/               # Raw book texts cleaned of headers and footers
│   │   ├── pre1900s/
│   │   └── post1900s/
│   ├── splits/            # book level train/dev/test splits
│   │   ├── train.txt
│   │   ├── dev.txt
│   │   └── test.txt
│   ├── dataset/           # passage level CSV datasets
│   │   ├── train.csv
│   │   ├── dev.csv
│   │   └── test.csv
│   └── metadata.csv       # book-to-author mapping (for LOAO analysis)
│
├── models/                # trained models
│   ├── tfidf_word.pkl
│   ├── tfidf_char.pkl
│   └── embeddings.pkl
│
├── scripts/               # all preprocessing, training, and evaluation code
│   ├── prepare_corpus.py
│   ├── train_tfidf_word.py
│   ├── train_tfidf_char.py
│   ├── train_embeddings.py
│   ├── evaluate_test.py
│   ├── run_loao.py
│   └── ablation_char_ngrams.py
│
├── requirements.txt
├── README.txt
└── venv/                  # Python virtual environment 

Software Requirements
    This project was developed and run on a Linux system.
    Required software and libraries:
        Python 3
        scikit-learn
        pandas
        numpy
        sentence-transformers
        torch
    All dependencies are in requirements.txt.
Setup Instructions
    I used a Python virtual environment.
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
Data Preparation
    Raw book files are stored in data/raw/, separated into pre1900s/ and post1900s/.
    Book-level train, development, and test splits are defined in data/splits/.
    To generate the passage-level datasets, run:
        python3 scripts/prepare_corpus.py
    This script loads books listed in the split files, splits each book into non-overlapping passages of around
    400 tokens, assigns each passage the label of its source book, and outputs train.csv, dev.csv, 
    and test.csv to data/dataset/.
Model Training
    Word TF-IDF Baseline (HW4 Extension)
        python3 scripts/train_tfidf_word.py
    This trains a logistic regression classifier using word-level TF-IDF features and saves the model to models/tfidf_word.pkl.
Character N-gram TF-IDF Model (Primary Model)
        python3 scripts/train_tfidf_char.py
    This trains the main model used in the final evaluation. It uses character-level TF-IDF features (3–5 n-grams) 
    and saves the trained model to models/tfidf_char.pkl.
Sentence Embedding Model
        python3 scripts/train_embeddings.py
    This script encodes passages using the MiniLM-L6-v2 sentence embedding model and trains a logistic regression 
    classifier on the resulting embeddings. The model is saved to models/embeddings.pkl.
Evaluation
    Final Test Evaluation (Run Once)
        python3 scripts/evaluate_test.py
    This script loads the trained character n-gram model and evaluates it on the held-out test set. It reports:
    Passage-level accuracy and macro F1
    Book-level accuracy and macro F1 using majority voting across passages
    This evaluation is performed once after all model selection is complete.
Leave-One-Author-Out (LOAO) Analysis
        python3 scripts/run_loao.py
    This experiment tests author-independent generalization by holding out all passages from one author at a time
     and evaluating performance on that unseen author. It uses training data only and is intended for analysis 
     rather than final scoring.
Character N-gram Ablation Study
        python3 scripts/ablation_char_ngrams.py
    This script evaluates different character n-gram ranges on the development set to determine which ranges 
    are most informative for the classification task.
Notes on Homework 4 Extension
    The core classification idea and baseline model originate from Homework 4, which was also implemented by the 
    author. The final project substantially expands that work by:
    Increasing the corpus size
    Moving from document-level to passage-level modeling
    Comparing multiple feature representations
    Adding author-independent evaluation
    Performing an ablation study
    Structuring the code into a full preprocessing, training, and evaluation pipeline
    None of this code was taken from a separate codebase.
Results Summary
    The best-performing model uses character-level TF-IDF features with 3–5 n-grams. On the held-out test set, 
    it achieves:
    Passage-level accuracy of approximately 0.82
    Book-level accuracy of approximately 0.75
    Detailed results and analysis are provided in the final report.

Pre-1900
    Train:
        Pride and Prejudice
        Sense and Sensibility
        North and South
        Great Expectations
        Middlemarch
        Frankenstein
    Dev:
        Oliver Twist
        Northanger Abbey
    Test:
        Wuthering Heights
        Emma
Post-1900
    Train:
        Sons and Lovers
        The Good Soldier
        Women in Love
        Howards End
        Dubliners
        A Gentleman of Leisure
    Dev:
        A Portrait of the Artist as a Young Man
        A Passage to India
    Test:
        Mrs Dalloway
        The Mysterious Affair at Styles
