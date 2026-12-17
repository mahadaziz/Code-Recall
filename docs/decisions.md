# Decisions

Each entry: the choice, why, what we rejected, and what would make us change it.

## Stage 1: Test set and baselines (2026-12-17)

### A function counts as changed if its text differs

**Choice:** Parse the touched file before and after the commit. A function that existed before counts as changed if its text (with decorators) differs afterwards, or if it's gone. Definitions sharing an ID are compared as a group.

**Why:** It has no ambiguous cases. A function that only moved, with the same text, correctly counts as unchanged.

**Rejected:** Mapping the diff's changed line numbers onto each function's lines in the parent. It only needs the parent to parse, but lines added right after a function's last line could belong to that function or be new code after it, and there's no clean way to tell.

**Would change our mind:** Reading answers and finding many functions counted as changed only because their indentation or whitespace moved.

### The 2015 date rule uses the committer date

**Choice:** "Dated 2015-01-01 or later" means the committer date, the day the commit landed. CLAUDE.md now says so.

**Why:** `git log --since` uses it, so the prototype most likely did too. It gives 383 questions against the prototype's 382; the author date gives 378.

**Rejected:** The author date.

**Would change our mind:** Nothing expected. The rule is now written down.

### Drop commits whose touched files don't parse

**Choice:** If a touched source file doesn't parse as Python 3, before or after the commit, the commit is dropped. This drops 1 Flask commit (mixed tabs and spaces in `flask/testing.py`).

**Why:** If either side can't be parsed, we can't tell which functions changed. Guessing would put wrong answers into the test set.

**Rejected:** Treating the unparseable side as having no functions, which would count every function in the file as removed. Or falling back to diff line mapping for those commits only, which mixes two definitions of "changed".

**Would change our mind:** If Scrapy, which had Python 2 code until 2016, loses many commits this way. Check that count at stage 7 before any scoring.

### A bot is an author named "...[bot]" or "ImgBotApp"

**Choice:** Drop authors whose name ends in `[bot]`, plus `ImgBotApp`, GitHub's image bot, which has no such suffix.

**Why:** Matching "bot" anywhere in the name would drop real people, such as "Marc Hernandez Cabot".

**Rejected:** Matching "bot" anywhere in the name or email.

**Would change our mind:** Finding another bot in either history without the suffix.

### Grep ties keep file order: path, then line

**Choice:** Functions are listed by file path (sorted), then by position in the file. Grep's stable sort keeps that order for ties.

**Why:** It reads "file order" literally, and the "names a function" row then matches the prototype exactly (58.4%).

**Rejected:** The order git lists files in. It's the same order in practice, but it isn't stated anywhere.

**Would change our mind:** Grep drifting more than 2 points from the prototype.

## Stage 2: Index and keyword search (2026-12-17)

Numbers here come from `evals/results/flask-search.json`, produced by `uv run python -m evals.run flask` from commit d1cdb9e.

### Keep BM25; drop Postgres full-text search

**Choice:** Keyword search is BM25, computed in Python over the tokens stored in Postgres.

**Why:** On Flask the two tied. BM25's recall@5 is 63.2% against 61.7% for Postgres's `ts_rank`, a difference of +1.5 points with a 95% interval of [-1.8, +4.7]. MRR goes the other way, 0.537 against 0.555. BM25 was kept because it leads on the main score, takes under half the time (95th percentile 3.1 ms against 8.0 ms, which includes a database round trip), and is the strongest baseline, which stage 3 has to beat anyway. Using it as our keyword half keeps the two the same thing.

**Rejected:** Postgres full-text search ranked by `ts_rank`. It was given the same tokens through a hand-built tsvector, because Postgres's own word splitter turns `open_session` into two words and loses the whole name. So the comparison measured only the ranking formula.

**Would change our mind:** A repo large enough that holding every function's tokens in memory at startup is too slow or too big. Postgres ranks inside the database.

### Split the query the way the code is split

**Choice:** A query word is searched whole and split, like identifiers in code: `send_file` also searches for `send` and `file`. The parts follow the query-word rules (at least 2 characters, no common words, no repeats). Grep still uses the unsplit words.

**Why:** With only the code split, BM25 was more than 2 points below the prototype on every row, and furthest on questions that name a function. Long functions with long docstrings, such as `send_file`, lost to short functions that only mention them, because BM25 marks long functions down. Several readings of "indexes each identifier whole and split" were tried in memory; only splitting the query came within 2 points of the prototype on all three rows. With it, BM25 scores 63.2%, 88.9% and 56.4% against the prototype's 64.3%, 89.6% and 57.6%. The diagnostic runs weren't recorded, so their numbers aren't quoted here.

**Rejected:** Splitting only the code, the literal reading of the baseline details. Nine settings were tried in all, in two batches, on the same 383 Flask questions. Four others left the query unsplit: the classic BM25 rarity formula, adding the path and name to the text, whole identifiers only, and code without strings and comments. Three were other ways of splitting the query: splitting on `_` alone, keeping common words among the parts, and splitting with the classic rarity formula. The first two of these also came within 2 points of the prototype. The chosen one was kept because it splits the query with the same function as the code and applies the same query-word rules. It also scored highest of the nine, so we can't show the choice was free of picking the best score; Scrapy is the check on that.

**Would change our mind:** Learning that the prototype did something else that also reproduces its table.

### A body is keyed by its text alone

**Choice:** The `bodies` table is keyed by the SHA-256 of a function's text. Path, name and line numbers live in the per-commit `functions` table, so a function that only moved, or an identical function in another file, shares one body.

**Why:** Tokens depend only on the text. The parent commits of the 383 questions have 117,301 function rows between them (some questions share a parent), and they point to 2,751 bodies.

**Rejected:** Storing each commit's functions in full, or keying bodies by path, name and text.

**Would change our mind:** Making the searchable text depend on the path or name, for example by adding the class name. The key would then have to include them.

### Database tests skip when Postgres isn't running

**Choice:** Tests that need Postgres skip with a message saying to run `docker compose up -d`. Each runs in its own throwaway schema.

**Why:** The parser and metric tests shouldn't need Docker.

**Rejected:** Failing them, or faking the database.

**Would change our mind:** CI in stage 7. There a skip would hide a broken database service, so CI should make them fail instead.
