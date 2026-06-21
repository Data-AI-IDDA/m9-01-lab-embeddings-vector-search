import json
import numpy as np
from sentence_transformers import SentenceTransformer

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

with open('knowledge_base.json', 'r', encoding='utf-8') as f:
    knowledge_base = json.load(f)

model = SentenceTransformer('all-MiniLM-L6-v2')

texts = [doc['text'] for doc in knowledge_base]
embeddings = model.encode(texts)

queries = [
    "my laptop won't switch on",
    "how do I stop being billed every month?",
    "access denied error when saving a file",
    "where do I leave my car in the evening?",
    "what's the wifi password?"
]

for query in queries:
    query_embedding = model.encode([query])[0]
    
    scores = []
    for i, doc_embedding in enumerate(embeddings):
        score = cosine_similarity(query_embedding, doc_embedding)
        scores.append((score, knowledge_base[i]))
    
    scores.sort(key=lambda x: x[0], reverse=True)
    
    print(f"Query: {query}")
    for score, doc in scores[:3]:
        print(f"Score: {score:.4f} | ID: {doc['id']} | Source: {doc['source']}\nText: {doc['text']}")
    print("-" * 50)
