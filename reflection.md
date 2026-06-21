# Reflection

**my laptop won't switch on**
The best match is kb-02. It shares the word "on". The embedding successfully maps "laptop" to "device", and "switch" to "turn/power".

**how do I stop being billed every month?**
The best match is kb-05. It shares no significant non-stop words (billed vs billing). The embedding captures the concept of cancelling a subscription instead of word-for-word matching.

**access denied error when saving a file**
The best match is kb-08. It shares "access", "denied", and "error". The embedding captures both the exact words and the semantic meaning.

**where do I leave my car in the evening?**
The best match is kb-01. It shares no non-stop words. The embedding maps "leave my car" to "park" and "evening" to "after 6pm".

This tells us that the embedding captures the underlying semantic meaning of the sentences, allowing it to match concepts even when the exact vocabulary differs.

**what's the wifi password? (Stretch)**
The top score for this query is low compared to the valid queries. We can use a similarity threshold (e.g., score < 0.3) to decide that "we don't actually have an answer for this" and return a fallback message instead of a low-relevance document.
