"""
train_model.py
----------------
Full training pipeline for the Fake News Detection project.

1. Load data
2. Clean & preprocess text (title + text combined)
3. Split into train/test sets
4. Vectorize text with TF-IDF
5. Train and compare multiple ML models
6. Evaluate the best model (accuracy, precision, recall, F1, confusion matrix)
7. Save the best model + vectorizer to disk for the web app to use
"""

import time

import joblib
import matplotlib
matplotlib.use("Agg")  # no display in this environment
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocess import clean_text

DATA_PATH = "data/fake_or_real_news.csv"
MODEL_DIR = "model"
RANDOM_STATE = 42


def load_and_prepare_data() -> pd.DataFrame:
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # Combine title + text for richer signal, then clean
    df["content"] = (df["title"].fillna("") + " " + df["text"].fillna(""))
    print("Cleaning text (this can take a minute)...")
    df["clean_content"] = df["content"].apply(clean_text)

    # Encode label: FAKE -> 1, REAL -> 0
    df["label_num"] = df["label"].map({"FAKE": 1, "REAL": 0})

    # Drop rows that ended up empty after cleaning
    df = df[df["clean_content"].str.len() > 0].reset_index(drop=True)

    print(f"Final dataset shape: {df.shape}")
    return df


def plot_class_distribution(df: pd.DataFrame):
    plt.figure(figsize=(5, 4))
    sns.countplot(x="label", data=df, hue="label", palette="Set2", legend=False)
    plt.title("Class Distribution: FAKE vs REAL")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/class_distribution.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_test, y_pred, model_name: str):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["REAL", "FAKE"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/confusion_matrix.png", dpi=150)
    plt.close()


def main():
    df = load_and_prepare_data()
    plot_class_distribution(df)

    X = df["clean_content"]
    y = df["label_num"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # --- TF-IDF Vectorization ---
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # --- Compare multiple models ---
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Passive Aggressive": PassiveAggressiveClassifier(max_iter=50, random_state=RANDOM_STATE),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    }

    results = []
    best_model = None
    best_model_name = None
    best_f1 = -1

    for name, model in models.items():
        start = time.time()
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        elapsed = time.time() - start

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        results.append({"Model": name, "Accuracy": acc, "F1 Score": f1, "Train Time (s)": round(elapsed, 2)})

        print(f"\n{'='*60}\n{name}\n{'='*60}")
        print(classification_report(y_test, y_pred, target_names=["REAL", "FAKE"]))

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
            best_y_pred = y_pred

    results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False)
    print("\n\nModel comparison summary:")
    print(results_df.to_string(index=False))
    results_df.to_csv(f"{MODEL_DIR}/model_comparison.csv", index=False)

    print(f"\nBest model: {best_model_name} (F1 = {best_f1:.4f})")
    plot_confusion_matrix(y_test, best_y_pred, best_model_name)

    # --- Save the best model + vectorizer + metadata ---
    joblib.dump(best_model, f"{MODEL_DIR}/best_model.pkl")
    joblib.dump(vectorizer, f"{MODEL_DIR}/tfidf_vectorizer.pkl")
    joblib.dump({"model_name": best_model_name, "f1_score": best_f1}, f"{MODEL_DIR}/metadata.pkl")

    print(f"\nSaved model, vectorizer, and metadata to '{MODEL_DIR}/'")
    print("Training complete! Run 'python app.py' to launch the web demo.")


if __name__ == "__main__":
    main()
