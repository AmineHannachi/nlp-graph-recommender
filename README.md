# NLP-Based Graph Recommendation System

> Sentiment analysis + graph community detection for intelligent product recommendations.

## Overview

This project combines **Natural Language Processing** and **Graph Theory** to build a recommendation system that understands *what users say* and *how they connect* to products.

**Key techniques:**
- **SBERT** (Sentence-BERT) for semantic embedding of customer reviews
- **Bipartite graph** modeling of user–product interactions (NetworkX)
- **Louvain community detection** for grouping similar users/products
- **Cosine similarity** for semantic product matching
- **Transformer-based sentiment analysis** (DistilBERT) with classical ML fallback

## Architecture

```
Customer Reviews
      │
      ▼
┌─────────────┐     ┌──────────────────────┐
│  Sentiment  │     │   SBERT Embeddings   │
│  Analysis   │     │  (product descriptions)│
└─────────────┘     └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Bipartite Graph      │
                    │  user ←→ product     │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Louvain Community   │
                    │  Detection           │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Top-K Recommendations│
                    │  (semantic + community)│
                    └──────────────────────┘
```

## Project Structure

```
nlp-recommender/
├── main.py                  # Full pipeline demo
├── requirements.txt
├── data/
│   └── generate_data.py     # Synthetic e-commerce data generator
├── src/
│   ├── recommender.py       # Graph-based recommender engine
│   └── sentiment.py         # Sentiment analysis (transformer + classical)
├── notebooks/
│   └── exploration.ipynb    # EDA and visualization
└── outputs/                 # Generated graphs and results
```

## Installation

```bash
git clone https://github.com/AmineHannachi/nlp-graph-recommender.git
cd nlp-graph-recommender
pip install -r requirements.txt
```

## Usage

```bash
# Run the full pipeline
python main.py
```

```python
# Or use modules directly
from src.recommender import GraphRecommender
from src.sentiment import SentimentAnalyzer

# Fit the recommender
rec = GraphRecommender()
rec.fit(interactions_df, products_df)

# Get recommendations
recs = rec.recommend(user_id="42", top_k=5)
print(recs)
```

## Key Results

| Metric | Value |
|---|---|
| Graph nodes | ~180 (users + products) |
| Graph edges | ~400 interactions |
| Communities detected (Louvain) | ~8 |
| Semantic similarity engine | SBERT `all-MiniLM-L6-v2` |
| Sentiment accuracy (LR fallback) | ~87% |

## Tech Stack

`Python` `SBERT` `HuggingFace Transformers` `NetworkX` `Scikit-learn` `Pandas` `PyTorch`

## Author

**Mohamed Amine Hannachi** — Engineering student at ESPRIT, specializing in Business Intelligence & Data Analytics.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/aminehannachi)
[![GitHub](https://img.shields.io/badge/GitHub-AmineHannachi-black)](https://github.com/AmineHannachi)
