"""
Lab: Search by Meaning, by Hand
================================
Embeds a small knowledge base and a handful of test queries with a real
embedding model, then ranks passages for each query using a cosine
similarity formula written by hand with NumPy -- no vector store, no
built-in `.search()` call.

How embeddings are produced
----------------------------
  1. If a GOOGLE_API_KEY environment variable is set, passages and queries
     are embedded with Gemini's `gemini-embedding-001`.
  2. Otherwise the script falls back to a local, keyless model via
     `sentence-transformers` (downloads a small model the first time it
     runs; no internet is needed after that).

Either way, the SAME embedding function/model is used for both the
passages and the queries, so every vector lives in the same space and a
dot product between them is meaningful.

Usage
-----
    export GOOGLE_API_KEY="your-free-gemini-key"   # optional
    python search.py
"""

import json
import os
import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.json")

TEST_QUERIES = [
    "my laptop won't switch on",
    "how do I stop being billed every month?",
    "access denied error when saving a file",
    "where do I leave my car in the evening?",
]

# Stretch goal: a query the knowledge base genuinely has no answer for.
STRETCH_QUERY = "what's the wifi password?"

GEMINI_MODEL = "gemini-embedding-001"
LOCAL_MODEL = "all-MiniLM-L6-v2"

TOP_K = 3


# ---------------------------------------------------------------------------
# 1. Load the knowledge base
# ---------------------------------------------------------------------------

def load_knowledge_base(path: str = KB_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 2. Embed text (Gemini if a key is present, otherwise a local model)
# ---------------------------------------------------------------------------

def _embed_with_gemini(texts: list[str], is_query: bool) -> np.ndarray:
    """Embed a batch of strings with Gemini's gemini-embedding-001."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"

    vectors = []
    for text in texts:
        response = client.models.embed_content(
            model=GEMINI_MODEL,
            contents=text,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.append(response.embeddings[0].values)
    return np.array(vectors, dtype=np.float64)


_local_model_cache = {}


def _embed_with_local_model(texts: list[str], is_query: bool) -> np.ndarray:
    """Embed a batch of strings with a local, keyless sentence-transformers model."""
    from sentence_transformers import SentenceTransformer

    if "model" not in _local_model_cache:
        _local_model_cache["model"] = SentenceTransformer(LOCAL_MODEL)
    model = _local_model_cache["model"]
    vectors = model.encode(list(texts), normalize_embeddings=False)
    return np.asarray(vectors, dtype=np.float64)


def embed_texts(texts: list[str], is_query: bool = False) -> np.ndarray:
    """
    Turn a list of strings into a (n, d) matrix of embeddings.

    Uses Gemini when GOOGLE_API_KEY is set, otherwise falls back to a local
    sentence-transformers model. The same function is called for both
    passages and queries, so both ends of the comparison are produced by
    the same model.
    """
    if os.environ.get("GOOGLE_API_KEY"):
        try:
            return _embed_with_gemini(texts, is_query)
        except Exception as exc:  # pragma: no cover - network/key issues
            print(f"[warn] Gemini embedding failed ({exc}); falling back to local model.\n")
    return _embed_with_local_model(texts, is_query)


# ---------------------------------------------------------------------------
# 3. Cosine similarity, written by hand with NumPy
# ---------------------------------------------------------------------------

def cosine_similarity(query_vector: np.ndarray, passage_matrix: np.ndarray) -> np.ndarray:
    """
    Cosine similarity between one query vector and every row of a passage
    matrix, computed from scratch:

        cos(theta) = (a . b) / (||a|| * ||b||)

    query_vector:    shape (d,)
    passage_matrix:  shape (n, d)
    returns:         shape (n,) -- one similarity score per passage
    """
    query_vector = np.asarray(query_vector, dtype=np.float64)
    passage_matrix = np.asarray(passage_matrix, dtype=np.float64)

    dot_products = passage_matrix @ query_vector              # (n,)
    query_norm = np.sqrt(np.sum(query_vector ** 2))            # scalar
    passage_norms = np.sqrt(np.sum(passage_matrix ** 2, axis=1))  # (n,)

    denominator = passage_norms * query_norm
    denominator = np.where(denominator == 0, 1e-12, denominator)  # avoid /0

    return dot_products / denominator


def top_k_matches(query: str, passages: list[dict], passage_vectors: np.ndarray, k: int = TOP_K):
    """Embed `query`, score it against every passage, return the top k."""
    query_vector = embed_texts([query], is_query=True)[0]
    scores = cosine_similarity(query_vector, passage_vectors)

    ranked_indices = np.argsort(-scores)[:k]
    return [(passages[i], float(scores[i])) for i in ranked_indices]


# ---------------------------------------------------------------------------
# 4. Run it
# ---------------------------------------------------------------------------

def print_results(query: str, results: list[tuple[dict, float]]):
    print(f'Query: "{query}"')
    for rank, (passage, score) in enumerate(results, start=1):
        snippet = passage["text"][:90] + ("..." if len(passage["text"]) > 90 else "")
        print(f'  {rank}. [{score:.4f}] {passage["id"]} ({passage["source"]}): {snippet}')
    print()


def main():
    backend = "Gemini gemini-embedding-001" if os.environ.get("GOOGLE_API_KEY") else "local sentence-transformers (all-MiniLM-L6-v2)"
    print(f"Embedding backend: {backend}\n")

    passages = load_knowledge_base()
    print(f"Loaded {len(passages)} passages from {KB_PATH}\n")

    print("Embedding all passages once...")
    passage_vectors = embed_texts([p["text"] for p in passages], is_query=False)
    print(f"Passage embedding matrix shape: {passage_vectors.shape}\n")

    print("=" * 70)
    print("TEST QUERIES")
    print("=" * 70)
    for query in TEST_QUERIES:
        results = top_k_matches(query, passages, passage_vectors)
        print_results(query, results)

    print("=" * 70)
    print("OPTIONAL STRETCH: a query the knowledge base does not cover")
    print("=" * 70)
    stretch_results = top_k_matches(STRETCH_QUERY, passages, passage_vectors)
    print_results(STRETCH_QUERY, stretch_results)
    print(
        "Compare the top score above to the top scores for the covered queries.\n"
        "A noticeably lower top score is the signal you'd use to set a\n"
        "similarity threshold below which the system should say "
        "\"I don't have an answer for that\" instead of returning its best guess."
    )


if __name__ == "__main__":
    main()
