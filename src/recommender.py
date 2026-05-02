"""
Graph-based recommendation system with NLP and community detection.
Uses SBERT embeddings, bipartite user-product graphs, and Louvain clustering.
"""

import pandas as pd
import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from community import best_partition  # python-louvain
import warnings
warnings.filterwarnings("ignore")


class ReviewEmbedder:
    """Encodes customer reviews using SBERT."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"[INFO] Loading SBERT model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Returns normalized sentence embeddings."""
        embeddings = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        return embeddings

    def semantic_similarity(self, texts: list[str]) -> np.ndarray:
        """Computes pairwise cosine similarity matrix."""
        embeddings = self.encode(texts)
        return cosine_similarity(embeddings)


class BipartiteGraphBuilder:
    """Builds a user-product bipartite graph from interaction data."""

    def __init__(self):
        self.graph = nx.Graph()

    def build(self, df: pd.DataFrame, user_col: str = "user_id",
              product_col: str = "product_id", weight_col: str = "rating") -> nx.Graph:
        """
        Constructs bipartite graph.
        Nodes: users (type=0) and products (type=1).
        Edges: weighted by rating/interaction strength.
        """
        for _, row in df.iterrows():
            u = f"user_{row[user_col]}"
            p = f"prod_{row[product_col]}"
            self.graph.add_node(u, bipartite=0, node_type="user")
            self.graph.add_node(p, bipartite=1, node_type="product")
            self.graph.add_edge(u, p, weight=row[weight_col])

        print(f"[INFO] Graph built: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")
        return self.graph

    def get_product_nodes(self) -> list:
        return [n for n, d in self.graph.nodes(data=True) if d.get("node_type") == "product"]

    def get_user_nodes(self) -> list:
        return [n for n, d in self.graph.nodes(data=True) if d.get("node_type") == "user"]


class CommunityDetector:
    """Detects communities in the graph using the Louvain algorithm."""

    def detect(self, graph: nx.Graph) -> dict:
        """Returns a dict mapping node -> community_id."""
        partition = best_partition(graph)
        n_communities = len(set(partition.values()))
        print(f"[INFO] Detected {n_communities} communities via Louvain")
        return partition

    def get_community_members(self, partition: dict, community_id: int) -> list:
        return [node for node, comm in partition.items() if comm == community_id]


class GraphRecommender:
    """
    Full recommendation pipeline:
    1. Encode reviews with SBERT
    2. Build bipartite user-product graph
    3. Detect communities with Louvain
    4. Recommend products via semantic similarity + graph proximity
    """

    def __init__(self):
        self.embedder = ReviewEmbedder()
        self.graph_builder = BipartiteGraphBuilder()
        self.community_detector = CommunityDetector()
        self.graph = None
        self.partition = None
        self.product_embeddings = None
        self.product_ids = None

    def fit(self, interactions_df: pd.DataFrame, products_df: pd.DataFrame):
        """
        Args:
            interactions_df: DataFrame with [user_id, product_id, rating]
            products_df: DataFrame with [product_id, description]
        """
        # Step 1: Build graph
        self.graph = self.graph_builder.build(interactions_df)

        # Step 2: Community detection
        self.partition = self.community_detector.detect(self.graph)

        # Step 3: Encode product descriptions
        print("[INFO] Encoding product descriptions with SBERT...")
        self.product_ids = products_df["product_id"].tolist()
        descriptions = products_df["description"].tolist()
        self.product_embeddings = self.embedder.encode(descriptions)

        print("[INFO] Recommender fitted successfully.")
        return self

    def recommend(self, user_id: str, top_k: int = 5, use_community: bool = True) -> pd.DataFrame:
        """
        Returns top-k product recommendations for a given user.

        Strategy:
        - Finds products the user has NOT interacted with
        - Scores them by semantic similarity to products the user liked
        - Optionally boosts products from the same Louvain community
        """
        user_node = f"user_{user_id}"

        if user_node not in self.graph:
            raise ValueError(f"User '{user_id}' not found in graph.")

        # Products already interacted with
        seen_products = {
            n.replace("prod_", "") for n in self.graph.neighbors(user_node)
        }

        # Average embedding of liked products (rating >= 4)
        liked_embeddings = []
        for neighbor in self.graph.neighbors(user_node):
            edge_data = self.graph[user_node][neighbor]
            if edge_data.get("weight", 0) >= 4:
                prod_id = neighbor.replace("prod_", "")
                if prod_id in [str(p) for p in self.product_ids]:
                    idx = [str(p) for p in self.product_ids].index(prod_id)
                    liked_embeddings.append(self.product_embeddings[idx])

        if not liked_embeddings:
            liked_embeddings = [self.product_embeddings.mean(axis=0)]

        user_vector = np.mean(liked_embeddings, axis=0, keepdims=True)

        # Cosine similarity to all products
        scores = cosine_similarity(user_vector, self.product_embeddings)[0]

        # Community boost
        user_community = self.partition.get(user_node, -1)
        community_bonus = 0.05

        results = []
        for i, pid in enumerate(self.product_ids):
            if str(pid) in seen_products:
                continue
            score = scores[i]
            if use_community:
                prod_node = f"prod_{pid}"
                if self.partition.get(prod_node) == user_community:
                    score += community_bonus
            results.append({"product_id": pid, "score": round(float(score), 4)})

        results_df = pd.DataFrame(results).sort_values("score", ascending=False).head(top_k)
        return results_df.reset_index(drop=True)
