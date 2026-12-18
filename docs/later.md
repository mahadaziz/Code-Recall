# Later

Ideas noticed along the way. Not for version 1.

- **A second marker for the fairness sample.** Have another person mark the same 50 Flask questions without seeing the first marks, and report how often they agree. Two sets of marks during stage 1 gave 14% and 22% unfair.
- **Docs-only commits get through the skip-word list.** Words like "document", "grammatical" and "importing" aren't on it, so some commits that only change docstrings become questions (Flask sample #18, #32). Changing the list changes the test rules, so decide this before any final run, never after seeing scores.
- **Report random's exact average, not one shuffle.** A random order's average recall@5 can be computed exactly. It would remove the luck from that row.
- **Stemming.** "sessions" doesn't match "session". Postgres's English configuration stems words, but it also splits `open_session` and drops the whole name, so it would need our own tokens run through a stemmer.
- **Long, well-documented functions rank low in BM25.** Its length penalty marks down functions like `send_file`, whose docstring makes them several times the average length. A separate field for the function's own name, or a smaller `b`, might help. Tune on Flask only.
- **Embed long functions in pieces.** Vector search misses a one-line detail inside a long function, such as a Range requests change in `send_file` or a `passthrough_errors` change in `Flask.run`. Embedding each function in overlapping chunks and keeping its best chunk might help. It would also remove the 2048-token cut on the longest functions.
- **An interval for MRR differences.** `evals.run` bootstraps only recall@5. Postgres against BM25 was the first time the two scores disagreed.
- **Functions BM25 scores 0 still get places in the fusion.** BM25 ranks every function, and those that share no word with the question tie at 0 in file order. Reciprocal rank fusion gives them credit for those places (3rd is worth ¼ at k=1), so when few functions match, whichever come first in the file get a boost. Leaving them out of the keyword ranking might help. Stage 3's scores include this behaviour. Tune on Flask only.
