"""
Sentiment analysis on customer reviews using transformers + classical ML fallback.
"""

import pandas as pd
import numpy as np
from transformers import pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
import re


class SentimentAnalyzer:
    """
    Dual-mode sentiment analyzer:
    - Primary: HuggingFace zero-shot / fine-tuned transformer
    - Fallback: SBERT embeddings + Logistic Regression
    """

    def __init__(self, use_transformer: bool = True):
        self.use_transformer = use_transformer
        self.classifier = None
        self.sbert = SentenceTransformer("all-MiniLM-L6-v2")
        self.lr_model = None
        self.label_encoder = LabelEncoder()

        if use_transformer:
            print("[INFO] Loading sentiment pipeline (distilbert)...")
            self.classifier = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
                truncation=True,
                max_length=512
            )

    def clean_text(self, text: str) -> str:
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"[^a-zA-ZÀ-ÿ0-9\s.,!?']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def predict_transformer(self, texts: list[str]) -> pd.DataFrame:
        """Run transformer-based sentiment prediction."""
        cleaned = [self.clean_text(t) for t in texts]
        results = self.classifier(cleaned)
        return pd.DataFrame([
            {
                "text": texts[i],
                "sentiment": r["label"].lower(),
                "confidence": round(r["score"], 4)
            }
            for i, r in enumerate(results)
        ])

    def fit_classical(self, texts: list[str], labels: list[str]):
        """Train SBERT + LR fallback model."""
        print("[INFO] Encoding with SBERT for classical model...")
        embeddings = self.sbert.encode(texts, normalize_embeddings=True)
        y = self.label_encoder.fit_transform(labels)
        self.lr_model = LogisticRegression(max_iter=1000, C=1.0)
        self.lr_model.fit(embeddings, y)
        print("[INFO] Classical model trained.")

    def predict_classical(self, texts: list[str]) -> pd.DataFrame:
        """Predict using SBERT + LR."""
        if self.lr_model is None:
            raise ValueError("Classical model not trained. Call fit_classical() first.")
        embeddings = self.sbert.encode(texts, normalize_embeddings=True)
        preds = self.lr_model.predict(embeddings)
        probas = self.lr_model.predict_proba(embeddings).max(axis=1)
        labels = self.label_encoder.inverse_transform(preds)
        return pd.DataFrame({
            "text": texts,
            "sentiment": labels,
            "confidence": np.round(probas, 4)
        })

    def predict(self, texts: list[str]) -> pd.DataFrame:
        """Auto-selects transformer or classical model."""
        if self.use_transformer and self.classifier:
            return self.predict_transformer(texts)
        return self.predict_classical(texts)

    def summarize(self, df: pd.DataFrame) -> dict:
        """Returns sentiment distribution summary."""
        counts = df["sentiment"].value_counts().to_dict()
        total = len(df)
        return {
            "total_reviews": total,
            "distribution": counts,
            "positive_rate": round(counts.get("positive", 0) / total, 3),
            "avg_confidence": round(df["confidence"].mean(), 3)
        }
