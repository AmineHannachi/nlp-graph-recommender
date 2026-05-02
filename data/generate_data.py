"""
Generates realistic synthetic e-commerce data for demo purposes.
"""

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

PRODUCTS = [
    {"product_id": 1, "name": "Wireless Headphones", "category": "Electronics",
     "description": "Premium noise-cancelling wireless headphones with 30h battery life and deep bass."},
    {"product_id": 2, "name": "Running Shoes", "category": "Sports",
     "description": "Lightweight running shoes with responsive cushioning for long-distance comfort."},
    {"product_id": 3, "name": "Python Cookbook", "category": "Books",
     "description": "Advanced Python recipes for data science, automation and software engineering."},
    {"product_id": 4, "name": "Yoga Mat", "category": "Sports",
     "description": "Non-slip eco-friendly yoga mat with alignment lines, 6mm thick."},
    {"product_id": 5, "name": "Smart Watch", "category": "Electronics",
     "description": "Fitness smart watch with heart rate monitor, GPS tracking and sleep analysis."},
    {"product_id": 6, "name": "Coffee Maker", "category": "Kitchen",
     "description": "Programmable drip coffee maker with thermal carafe, brews 12 cups."},
    {"product_id": 7, "name": "Data Science Handbook", "category": "Books",
     "description": "Comprehensive guide to machine learning, statistics and data visualization."},
    {"product_id": 8, "name": "Resistance Bands", "category": "Sports",
     "description": "Set of 5 resistance bands for full-body workout, portable and durable."},
    {"product_id": 9, "name": "Mechanical Keyboard", "category": "Electronics",
     "description": "Compact mechanical keyboard with RGB backlight and tactile switches."},
    {"product_id": 10, "name": "Blender", "category": "Kitchen",
     "description": "High-speed blender for smoothies, soups and nut butters, 1200W motor."},
]

REVIEWS_POSITIVE = [
    "Absolutely love this product, works perfectly!",
    "Great quality, fast shipping, highly recommend.",
    "Exceeded my expectations, will buy again.",
    "Very comfortable and durable, great value for money.",
    "Amazing product, exactly as described.",
    "Best purchase I made this year!",
    "Works like a charm, very satisfied.",
    "Five stars, no complaints whatsoever.",
]

REVIEWS_NEGATIVE = [
    "Disappointed with the quality, broke after one week.",
    "Not as described, very poor packaging.",
    "Stopped working after two uses, waste of money.",
    "Customer service was unhelpful and slow.",
    "Would not recommend, bad experience overall.",
    "Overpriced for what you get.",
    "Poor build quality, expected better.",
]

REVIEWS_NEUTRAL = [
    "It's okay, nothing special but does the job.",
    "Average product, not bad but not great either.",
    "Decent quality for the price.",
    "Works as expected, nothing more nothing less.",
    "Shipping was slow but product is fine.",
]


def generate_interactions(n_users: int = 100, n_interactions: int = 500) -> pd.DataFrame:
    records = []
    for _ in range(n_interactions):
        user_id = random.randint(1, n_users)
        product_id = random.randint(1, len(PRODUCTS))
        rating = random.choices([1, 2, 3, 4, 5], weights=[5, 10, 20, 35, 30])[0]
        if rating >= 4:
            review = random.choice(REVIEWS_POSITIVE)
        elif rating <= 2:
            review = random.choice(REVIEWS_NEGATIVE)
        else:
            review = random.choice(REVIEWS_NEUTRAL)
        records.append({
            "user_id": user_id,
            "product_id": product_id,
            "rating": rating,
            "review": review
        })
    df = pd.DataFrame(records).drop_duplicates(subset=["user_id", "product_id"])
    return df


def generate_products() -> pd.DataFrame:
    return pd.DataFrame(PRODUCTS)


if __name__ == "__main__":
    interactions = generate_interactions()
    products = generate_products()
    interactions.to_csv("data/interactions.csv", index=False)
    products.to_csv("data/products.csv", index=False)
    print(f"[INFO] Generated {len(interactions)} interactions and {len(products)} products.")
