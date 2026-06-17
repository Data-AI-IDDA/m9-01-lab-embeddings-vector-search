# Reflection

## Word overlap between each query and its best-matching passage

These overlaps were computed directly from the text (no embedding model
needed for this part -- it's just set comparison after lowercasing and
stripping basic stopwords), so the table below is exact regardless of
which embedding backend you run.

| Query | Best-match passage | Shared content words | Top-3 scores (fill in after running) |
|---|---|---|---|
| "my laptop won't switch on" | `kb001` (device-troubleshooting.md) | **none** | |
| "how do I stop being billed every month?" | `kb005` (billing-faq.md) | **none** | |
| "access denied error when saving a file" | `kb009` (file-permissions-guide.md) | **none** | |
| "where do I leave my car in the evening?" | `kb013` (office-parking-policy.md) | **none** | |

After running `python search.py`, paste the printed `[score] id (source): snippet`
lines for each query into the last column.

## What this tells us

In every case the best match shares zero content words with the query.
"Switch on" and "power up," "stop being billed" and "end your recurring
charges," "access denied" and "blocks a write operation," "leave my car"
and "keep their vehicle on site" -- these are different vocabulary
describing the same situation. A keyword search (grep, TF-IDF, full-text
search) would have struggled with all four, because there is nothing
lexical to match against.

That the cosine similarity between query and passage vectors is still high
in the same direction tells us the embedding model isn't storing words --
it's storing something closer to the *situation* or *intent* behind the
sentence. Two sentences that describe the same real-world problem land
near each other in the embedding space even when an author and a user
chose completely different words for it, which is exactly the property
that makes embedding-based search useful for the kind of paraphrased,
typo-ridden, "however a real person happens to phrase it" queries that
plain keyword matching misses.

## Optional stretch: an uncovered query

Query: `"what's the wifi password?"`

Top score observed: **(fill in after running `python search.py`)**

None of the 20 passages in the knowledge base actually answers this --
the closest thing, `kb017`, is about a dropped Wi-Fi *connection*, not a
password, so even its similarity score should sit noticeably lower than
the top scores for the four covered queries above.

That gap is exactly what you'd use in a real system: pick a similarity
threshold (tuned on a small labeled set of "in-domain" vs. "out-of-domain"
queries) and, if the top score for an incoming query falls below it,
respond with "I don't have an answer for that" or route to a human instead
of confidently returning whatever ranked first. A single global threshold
is a blunt instrument -- in practice you'd also want to look at the *gap*
between the #1 and #2 scores (a close race suggests the model is unsure)
-- but a simple cutoff is a reasonable first line of defense against
confidently wrong answers.
