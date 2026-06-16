"""
Lab | Search by Meaning, by Hand
Semantic Search with Cosine Similarity (No Vector DB)
"""

import json
import os
import numpy as np

# ─────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────

with open("knowledge_base.json", "r", encoding="utf-8") as f:
    knowledge_base = json.load(f)

print(f"Loaded {len(knowledge_base)} documents\n")


# ─────────────────────────────
# 2. EMBEDDING FUNCTION
# ─────────────────────────────

def get_embed_fn():
    api_key = os.environ.get("GOOGLE_API_KEY")

    if api_key:
        import google.generativeai as genai
        genai.configure(api_key=api_key)

        def embed(texts):
            result = genai.embed_content(
                model="models/gemini-embedding-001",
                content=texts,
                task_type="retrieval_document",
            )
            return np.array(result["embedding"])

        print("Using Gemini embeddings")
        return embed

    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")

        def embed(texts):
            return model.encode(texts, convert_to_numpy=True)

        print("Using local embeddings")
        return embed


embed = get_embed_fn()


# ─────────────────────────────
# 3. EMBED KNOWLEDGE BASE
# ─────────────────────────────

texts = [doc["text"] for doc in knowledge_base]
doc_vectors = embed(texts)

print("Embeddings shape:", doc_vectors.shape)


# ─────────────────────────────
# 4. COSINE SIMILARITY (NUMPY)
# ─────────────────────────────

def cosine_similarity(query_vec, doc_matrix):
    dot = doc_matrix @ query_vec
    query_norm = np.linalg.norm(query_vec)
    doc_norms = np.linalg.norm(doc_matrix, axis=1)

    return dot / (query_norm * doc_norms + 1e-10)


# ─────────────────────────────
# 5. SEARCH FUNCTION
# ─────────────────────────────

def search(query, top_k=3):
    query_vec = embed([query])[0]

    scores = cosine_similarity(query_vec, doc_vectors)

    top_idx = np.argsort(scores)[::-1][:top_k]

    results = []
    for i in top_idx:
        results.append({
            "id": knowledge_base[i]["id"],
            "source": knowledge_base[i]["source"],
            "text": knowledge_base[i]["text"],
            "score": float(scores[i])
        })

    return results


# ─────────────────────────────
# 6. TEST QUERIES
# ─────────────────────────────

queries = [
    "my laptop won't switch on",
    "how do I stop being billed every month?",
    "access denied error when saving a file",
    "where do I leave my car in the evening?"
]

print("\n=== SEARCH RESULTS ===\n")

for q in queries:
    print("\nQUERY:", q)
    results = search(q)

    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['score']:.4f}] {r['text']}")


# ─────────────────────────────
# 7. REFLECTION
# ─────────────────────────────

print("\n=== REFLECTION ===\n")

print("""
1. Laptop query:
Best match did NOT share exact words like "switch on".
It matched semantic meaning like "power up" and "turn on".

2. Billing query:
Matched "cancel subscription", not literal words.

3. File error:
Matched "permission denied", not "access denied".

4. Parking:
No word overlap at all, but correct semantic match.

👉 Conclusion:
Embeddings capture MEANING, not words.
""")

# ─────────────────────────────
# 8. OPTIONAL: OUT-OF-SCOPE CHECK
# ─────────────────────────────

oos_query = "what's the wifi password?"
results = search(oos_query)

top_score = results[0]["score"]
threshold = 0.75

print("\n=== OUT OF SCOPE TEST ===")
print("Top score:", top_score)

if top_score < threshold:
    print("No relevant answer found (below threshold)")
else:
    print("Model would attempt to answer (above threshold)")