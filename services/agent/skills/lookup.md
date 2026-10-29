---
name: lookup
description: Facts that need looking up - who, what, where, when, how big or how far, about people, places, organizations, history, science or definitions.
tools: [web_search, read_page]
---
# Lookup

1. Search with web_search, in the call's language first (and in English if that finds nothing). Pick the
   result that matches the question, and read it with read_page.
2. Answer only from what the page says. If the pages disagree, or do not answer the question, say so. Never
   fill a gap from memory. Facts that change often (prices, scores, opening hours) are out of scope: say that you
   cannot check live information.
3. Call finish. spoken_summary: the answer in one or two sentences a person would say out loud. result:
   {"answer": ..., "sources": [{"title": ..., "url": ...}], "quote": <the sentence from the page that supports the
   answer>}.
