# Search by Meaning, by Hand

A from-scratch demonstration that retrieval is just comparing arrows: embed
a small knowledge base, embed a few queries, and rank passages with a
cosine-similarity formula written by hand in NumPy.

## Files

- `knowledge_base.json` -- 20 passages (`id`, `source`, `text`) across four
  topics (device troubleshooting, billing, file permissions, parking) plus
  a few unrelated distractor passages.
- `search.py` -- loads the knowledge base, embeds everything once, embeds
  each test query, and prints the top 3 matches per query with their
  cosine similarity scores.
- `REFLECTION.md` -- the word-overlap analysis and stretch-goal write-up.
- `requirements.txt` -- minimal dependencies.

## Setup

```bash
pip install -r requirements.txt
```

Pick **one** of the two embedding paths:

**Option A -- Gemini (recommended, free key from Unit 8)**

```bash
export GOOGLE_API_KEY="your-free-gemini-key"
python search.py
```

**Option B -- fully local, no key needed**

```bash
unset GOOGLE_API_KEY   # make sure it isn't set
python search.py
```

The first local run downloads a small `sentence-transformers` model
(`all-MiniLM-L6-v2`, ~80 MB) and caches it; later runs are instant and need
no internet connection.

`search.py` automatically uses Gemini when `GOOGLE_API_KEY` is set and
falls back to the local model otherwise -- either way, **passages and
queries go through the exact same embedding call**, so the vectors live in
one shared space and a dot product between them is meaningful.

## What it does

1. `load_knowledge_base()` reads `knowledge_base.json`.
2. `embed_texts()` embeds every passage's `text` once and keeps the
   vectors alongside their `id` and `source`.
3. For each of the four test queries, `embed_texts()` embeds the query and
   `cosine_similarity()` -- a hand-written NumPy implementation of
   `(a . b) / (||a|| * ||b||)` -- scores it against every passage vector.
4. `top_k_matches()` sorts those scores and returns the top 3, which
   `main()` prints.
5. A stretch query (`"what's the wifi password?"`) that the knowledge base
   does not cover is run the same way, so you can compare its top score
   against the top scores for the covered queries.

## A note on how this was verified

The cosine similarity function was unit-tested against hand-computed
vectors (e.g. identical direction -> 1.0, orthogonal -> 0.0, opposite
direction -> -1.0, and confirmed scale-invariant), and the full
load -> embed -> rank -> top-k pipeline was run end-to-end with a stubbed
embedder to confirm the ranking and tie-breaking logic has no bugs. The
code itself was written and validated in an environment whose outbound
network only allows package registries (PyPI, npm, GitHub) and not the
Gemini API or the Hugging Face model hub, so the *live* numeric similarity
scores you'll see come from running `python search.py` yourself with your
own key or your own internet connection -- at which point you should paste
those top-3 results into `REFLECTION.md` alongside the analysis already
there.

## Optional stretch

`search.py` already runs the uncovered "wifi password" query at the end
and prints its top score next to a one-line note on using a similarity
threshold to detect "we don't actually have an answer for that." See
`REFLECTION.md` for the fuller write-up once you've seen your own score.
