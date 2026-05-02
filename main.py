"""
Full pipeline demo: sentiment analysis + graph-based recommendation.
Run: python main.py
"""

import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from data.generate_data import generate_interactions, generate_products
from src.sentiment import SentimentAnalyzer
from src.recommender import GraphRecommender


def run_pipeline():
    print("=" * 60)
    print("  NLP Graph-Based Recommendation System")
    print("  By Mohamed Amine Hannachi — ESPRIT")
    print("=" * 60)

    # ── 1. Generate synthetic data ──────────────────────────────
    print("\n[STEP 1] Generating data...")
    interactions_df = generate_interactions(n_users=80, n_interactions=400)
    products_df = generate_products()
    print(f"  {len(interactions_df)} interactions | {len(products_df)} products")

    # ── 2. Sentiment Analysis ───────────────────────────────────
    print("\n[STEP 2] Sentiment analysis on reviews...")
    analyzer = SentimentAnalyzer(use_transformer=False)

    sample_reviews = interactions_df["review"].tolist()
    labels = interactions_df["rating"].apply(
        lambda r: "positive" if r >= 4 else ("negative" if r <= 2 else "neutral")
    ).tolist()

    analyzer.fit_classical(sample_reviews, labels)
    results_df = analyzer.predict_classical(sample_reviews[:20])
    summary = analyzer.summarize(results_df)

    print(f"  Sentiment summary (sample of 20 reviews):")
    for k, v in summary.items():
        print(f"    {k}: {v}")

    # ── 3. Build recommender ────────────────────────────────────
    print("\n[STEP 3] Building graph-based recommender...")
    recommender = GraphRecommender()
    recommender.fit(interactions_df, products_df)

    # ── 4. Generate recommendations ─────────────────────────────
    print("\n[STEP 4] Generating recommendations...")
    test_users = interactions_df["user_id"].value_counts().head(3).index.tolist()

    for user_id in test_users:
        print(f"\n  Recommendations for User {user_id}:")
        try:
            recs = recommender.recommend(user_id=str(user_id), top_k=3)
            for _, row in recs.iterrows():
                pid = int(row["product_id"])
                name = products_df.loc[products_df["product_id"] == pid, "name"].values
                name = name[0] if len(name) > 0 else "Unknown"
                print(f"    - {name} (score: {row['score']})")
        except ValueError as e:
            print(f"    [WARN] {e}")

    print("\n[DONE] Pipeline completed successfully.")


if __name__ == "__main__":
    run_pipeline()
