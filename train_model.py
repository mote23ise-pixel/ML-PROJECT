"""
Train a sentiment analysis model on the IMDB dataset.
Saves model.pkl and vectorizer.pkl for use in the Flask app.
"""

import re
import pickle
import nltk
from nltk.corpus import stopwords
from sklearn.datasets import load_files
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from datasets import load_dataset

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))


def preprocess(text):
    """Lowercase, remove HTML/special chars, strip stopwords."""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)       # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)


def main():
    print("Loading IMDB dataset...")
    dataset = load_dataset("imdb")

    train_texts = [preprocess(t) for t in dataset["train"]["text"]]
    train_labels = dataset["train"]["label"]   # 0 = negative, 1 = positive
    test_texts  = [preprocess(t) for t in dataset["test"]["text"]]
    test_labels  = dataset["test"]["label"]

    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_texts)
    X_test  = vectorizer.transform(test_texts)

    print("Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train, train_labels)

    print("\nEvaluation on test set:")
    preds = model.predict(X_test)
    print(classification_report(test_labels, preds, target_names=["Negative", "Positive"]))

    
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Saved model.pkl and vectorizer.pkl")


if __name__ == "__main__":
    main()
