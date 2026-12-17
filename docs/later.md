# Later

Ideas noticed along the way. Not for version 1.

- **A second marker for the fairness sample.** Have another person mark the same 50 Flask questions without seeing the first marks, and report how often they agree. Two sets of marks during stage 1 gave 14% and 22% unfair.
- **Docs-only commits get through the skip-word list.** Words like "document", "grammatical" and "importing" aren't on it, so some commits that only change docstrings become questions (Flask sample #18, #32). Changing the list changes the test rules, so decide this before any final run, never after seeing scores.
- **Report random's exact average, not one shuffle.** A random order's average recall@5 can be computed exactly. It would remove the luck from that row.
