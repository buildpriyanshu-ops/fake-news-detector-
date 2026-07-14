"""
app.py
-------
Flask web app that serves the trained fake-news-detection model.
Run with: python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import joblib
from flask import Flask, render_template, request

from preprocess import clean_text

app = Flask(__name__)

# Load trained artifacts once at startup
model = joblib.load("model/best_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")
metadata = joblib.load("model/metadata.pkl")


def predict_news(text: str):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]  # 1 = FAKE, 0 = REAL

    # Not all sklearn models expose predict_proba (e.g. LinearSVC doesn't by default)
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        confidence = round(max(proba) * 100, 2)
    elif hasattr(model, "decision_function"):
        score = model.decision_function(vec)[0]
        # squash decision score into a rough 0-100 "confidence" for display purposes
        confidence = round(min(99.9, 50 + abs(score) * 15), 2)

    label = "FAKE" if pred == 1 else "REAL"
    return label, confidence


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    input_text = ""

    if request.method == "POST":
        input_text = request.form.get("news_text", "").strip()
        if input_text:
            result, confidence = predict_news(input_text)

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        input_text=input_text,
        model_name=metadata["model_name"],
        model_f1=round(metadata["f1_score"] * 100, 2),
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
