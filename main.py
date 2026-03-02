from fastapi import FastAPI
from pydantic import BaseModel
from newspaper import Article
import joblib

app = FastAPI()

# 🔹 Load trained model and vectorizer (only once at startup)
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

class NewsRequest(BaseModel):
    text: str | None = None
    url: str | None = None


@app.post("/predict")
def predict_news(data: NewsRequest):

    content = ""

    # 🔹 Case 1: URL provided
    if data.url:
        try:
            article = Article(data.url)
            article.download()
            article.parse()
            content = article.text

            if not content:
                return {
                    "label": "Error",
                    "confidence": 0.0,
                    "message": "Could not extract content from URL"
                }

        except Exception:
            return {
                "label": "Error",
                "confidence": 0.0,
                "message": "Invalid or unreachable URL"
            }

    # 🔹 Case 2: Text provided
    elif data.text:
        content = data.text

    else:
        return {
            "label": "Error",
            "confidence": 0.0,
            "message": "No input provided"
        }

    # 🔥 REAL ML LOGIC STARTS HERE

    # Transform text using TF-IDF
    text_vector = vectorizer.transform([content])

    # Predict
    prediction = model.predict(text_vector)[0]
    probability = model.predict_proba(text_vector)[0][prediction]

    label = "Fake" if prediction == 1 else "Real"

    return {
        "label": label,
        "confidence": round(float(probability), 2)
    }