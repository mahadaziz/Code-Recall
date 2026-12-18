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

## Stage 3: Vector and combined search (2026-12-18)

Numbers here come from `evals/results/flask-search.json`, produced by `uv run python -m evals.run flask`. The final run is from commit ee7b8c1 (results committed in 7e0ff1e). Earlier runs: source embedded alone, from 82b4b98 (in 595f090); path and name added, from 61b7c92 (in c9924c9); the k sweep, from 1a31a9f (in c756056).

### Combined search, merged with reciprocal rank fusion at k=1

**Choice:** Search merges the BM25 ranking and the vector ranking with `rrf` at k=1 (`search.RRF_K`).

**Why:** It is the best method found, on all three rows. Recall@5 is 64.9%, 92.2% and 57.7% (all questions, names a function, doesn't) against BM25's 63.2%, 88.9% and 56.4%. It does **not** beat BM25 with an interval above zero, which was the stage's goal: on all questions the difference is +1.7 points, with a 95% interval of [-1.2, +4.6]. Only questions that name a function show a gain above zero, +3.3 [+0.5, +6.9]. The stage allowed two rounds of changes, then says to move on with the best method found. Vector search alone is well behind BM25: -11.5 [-16.5, -6.7].

**Rejected:**
- Six values of k, all tried in one run on the same 383 Flask questions:

  | k | recall@5, all | Difference from BM25 |
  |---|---|---|
  | 1 | 64.9% | +1.7 [-1.2, +4.6] |
  | 5 | 64.5% | +1.3 [-1.7, +4.2] |
  | 10 | 63.5% | +0.3 [-2.8, +3.4] |
  | 20 | 62.7% | -0.5 [-3.7, +2.7] |
  | 30 | 62.0% | -1.1 [-4.5, +2.3] |
  | 60 | 61.7% | -1.5 [-5.0, +2.1] |

  k=60 was the plan's starting point. With it, a function ranked first by BM25 but far down by vector fell below functions both ranked in the middle. A smaller k makes a first place count for more. Recall rises steadily as k falls, and 1 is the lowest value tried, so a lower one might score higher still. It wasn't tried, because the stage allowed only two rounds. k=1 was picked as the best of six on the same questions, so its +1.7 is likely a little high; Scrapy is the check.
- BM25 alone. On Flask it ties with combined search, is much faster (95th percentile 3.2 ms against 112.7 ms) and needs no model. Combined was kept because it leads on every row and gives the stage 6 agent a search by meaning, which grep can't do.

**Would change our mind:** For version 1, nothing: changing the method after seeing Scrapy would be tuning on the final test. If Scrapy shows combined at or below BM25, the README says so, and that vector search didn't earn its cost. A use where a tenth of a second per search, or loading a model, matters would favour BM25 alone.

### Embed the path and qualified name with the code

**Choice:** Each function is embedded as a `# path qualname` line followed by its source (`embed.TEXT_FORMAT`). Vectors are keyed by body hash, path, qualified name and model revision, so a function that moves gets a new vector. Bodies are still keyed by text alone, as the stage 2 entry on bodies anticipated.

**Why:** The first run embedded the source alone. Its failures included vector search finding the right topic in the wrong class, such as `Request.blueprint` above the `Blueprint` methods, because a method's source doesn't say which class it belongs to. With the path and name, vector recall@5 went from 49.7% to 51.7% on all questions and from 38.8% to 41.3% on questions that don't name a function. Combined search at k=60 went from 60.9% to 61.7%. No row went down. The gain is small and may be chance; it was kept because it adds no setting to tune.

**Rejected:** Embedding the source alone, with one vector per distinct body.

**Would change our mind:** A repo where many functions move between files, making re-embedding costly. Or embedding long functions in pieces (see `docs/later.md`), which would mean rethinking what each piece starts with.

### Load CodeRankEmbed without `trust_remote_code`

**Choice:** The model is built from `transformers`' own NomicBert class plus CLS pooling, at a pinned revision, without downloading the model repo's Python files. Text is cut at 2048 tokens, the model's maximum, so the longest functions, such as `send_file` and `Flask.__init__`, lose their ends.

**Why:** `trust_remote_code=True` runs code downloaded with the model. The built-in class loads every weight, with none missing or unused, and a test checks that each of five questions ranks its own function first among the five. Sentence-transformers' own loader rejects a setting in the model repo's config, so the model is put together from its two parts.

**Rejected:** `trust_remote_code=True`, as the model card says.

**Would change our mind:** A model revision or `transformers` version where the built-in class no longer fits the weights. The load would then report missing weights, or the embed tests would fail.

### Exact vector search, no approximate index

**Choice:** Postgres compares the question's vector with every function's vector at the commit, by cosine distance.

**Why:** The plan says to add an approximate index only if measured speed needs it. Vector search's 95th percentile is 112.4 ms on a laptop CPU, including embedding the question. Exact search can't miss a function the way an index can.

**Rejected:** An HNSW or IVFFlat index. Each adds settings and can miss results.

**Would change our mind:** A repo where the database part of the search, timed apart from embedding the question, takes a large share of the time. Check at stage 7 on Scrapy.

## Stage 4: MCP server (2026-12-18)

This stage has no new scores. The server uses stage 3's combined search unchanged. Checked by `uv run pytest -q` (in-memory tests of both tools) and by a Claude Code session that found `SessionInterface.should_set_cookie` on Flask's pinned commit with one `search_code` call, then read it with `get_function`.

### Indexing and serving are separate commands; the server only reads

**Choice:** `code-recall index` stores a commit's functions and embeds any without a vector. `code-recall serve` starts only on a commit that is already indexed; otherwise it stops and prints the index command to run. Its database connection is set so that Postgres refuses any write.

**Why:** Embedding a commit full of new functions can take many minutes on a laptop CPU, and an MCP client waits only seconds for a server to start. A server that can't write can't change the index, whatever a caller sends it. Stage 6 starts the server on question parents that `evals.run` has already indexed.

**Rejected:** One `serve` command that indexes and embeds the commit at startup when needed. Easier to use, but startup could take minutes and the server would need write access.

**Would change our mind:** Embedding fast enough (a GPU, or a hosted model) that indexing a new commit takes seconds.

### `get_function` looks up the index, never a file

**Choice:** At startup the server loads the commit's functions, with their source, into memory. `get_function` compares the path and qualified name with that list and returns every match in file order.

**Why:** The source is already stored and checked against git (below). The path is only compared with stored strings, so an absolute path or `../` can't reach a file; a test checks this.

**Rejected:** Reading the file from git at that commit and cutting out the lines. Same text, but the caller's path would be used to read something.

**Would change our mind:** A repo whose functions at one commit don't fit in memory. Then it would be one SQL query per call instead.

### Previews and `get_function` return text exactly as in the file

**Choice:** `search_code`'s preview is the function's first 5 lines and `get_function` returns all of it, both with the file's own indentation, decorators included.

**Why:** One rule for both tools, and the text matches what an editor shows at the given lines, which stage 5's `path:line` citations rely on. The first version removed the shared indentation from previews only; the Claude Code session pointed out that the two tools then showed the same code in two shapes.

**Rejected:** Removing the indentation from previews only (the first version), or from both (`get_function` would no longer match the file).

**Would change our mind:** Tool results long enough for a few spaces per line to matter to the model's context.

### Check stored line ranges and source text against git

**Choice:** `evals.run` now checks that every stored function's line range and source text equal what the parser gets from git, at every question's parent commit, as well as its ID, order and tokens.

**Why:** Search scores never used them, but the tools show both. Agreed in the stage 2 review. `uv run python -m evals.run flask` passed the check, with recall and MRR unchanged from the stage 3 results. A one-off script, not committed, also cut each stored line range out of git's raw file bytes without our parser, and found no differences.

**Rejected:** Relying on the tiny-repo unit test, the only check of line numbers before.

**Would change our mind:** Nothing; the check is cheap.

## Stage 5: Cited answers (2026-12-18)

Scored numbers come from `evals/results/flask-ask-llama3.1-8b.json`, produced by `uv run python -m evals.ask evals/testsets/flask-ask.json --model llama3.1:8b` from commit 3593384, then scored with the same command plus `--score`. Mahad wrote the 20 questions and answer keys and marked every answer. Practice numbers come from `evals/results/flask-ask-practice-llama3.1-8b.json` (commit 3383755) and `-llama3.2-3b.json` (commit 5ff5177): 5 questions Claude wrote and marked, kept out of the scored 20.

Scored results: of 15 answerable questions, 6 correct, 7 partial, 2 wrong. Where search found every needed function (10 questions): 5 correct, 4 partial, 1 wrong. Where it missed some (5): 1 correct, 3 partial, 1 wrong. Of 5 questions the code can't answer, the model refused 3 and answered 2 from code that looks related but isn't. Of 34 citations, the code check dropped none, and Mahad marked 17 as supporting their claim. Mean time per answer was 68.8 s, largest prompt 3,589 tokens. There is no baseline for `ask`, such as the same model with no functions, so these numbers don't show that retrieval helps.

### Answers come from llama3.1:8b, not llama3.2:3b

**Choice:** `ask` uses `llama3.1:8b` in Ollama (`ask.DEFAULT_MODEL`), at temperature 0 and seed 0.

**Why:** On the 5 practice questions, the 8B answered 3 of 4 answerable ones correctly and 8 of its 9 citations supported their claims. The 3B answered 1 correctly and none of its 7 citations supported their claims. Both refused the one question the code couldn't answer. These marks were Claude's, on Claude's questions, so they only chose between the two models; they aren't a score.

**Rejected:** `llama3.2:3b`. It took 27.2 s per answer against the 8B's 63.8 s, but its citations didn't back what it said.

**Would change our mind:** Stage 6 first tries the local model on 10 questions. If the 8B can't call tools reliably, or 400 agent runs would take too long on this laptop, the plan says to show Mahad the failures and a hosted model's projected cost before switching.

### The reply's shape is fixed by a JSON schema

**Choice:** Ollama gets `ask.ANSWER_SCHEMA` as its `format`: whether the functions answer the question, the answer, and a list of path and line citations.

**Why:** Ollama holds the model to that shape as it writes, so the code never parses citations out of free text. Every scored and practice reply parsed.

**Rejected:** Asking for a "Sources:" list in plain text and pulling `path:line` out with a pattern. Models vary the format, and a missed match would look like a missing citation.

**Would change our mind:** A runtime without structured outputs, or a test showing that the fixed shape makes answers worse than free text.

### Ollama must fail rather than cut a prompt

**Choice:** Every request sends `"truncate": false` with a 12,288-token context. Each scored answer records Ollama's prompt token count next to the prompt's length in characters.

**Why:** By default, Ollama silently drops the start of a prompt that doesn't fit its context, and the model then answers from part of the code. That was seen in a scratch test, which wasn't recorded. With `truncate` off, a prompt that doesn't fit is an error, which the run reports. Characters per token stayed between 3.81 and 4.20 on all 20 scored prompts, so none was cut.

**Rejected:** Ollama's default.

**Would change our mind:** Nothing; a cut prompt is a silent wrong answer.

### A citation counts only inside a retrieved function, once

**Choice:** The code keeps a citation only if its line falls inside one of the retrieved functions in the same file. Any other is dropped and reported. A line cited twice counts once, because the reply doesn't tie citations to claims.

**Why:** It is what the stage asked for: it proves the model cited code it was shown. It does **not** prove the line supports the claim. It dropped none of the 34 scored citations, and half of them don't support their claim, so only a person's marks measured support. The repeat rule came after the first scored run: #4 cited one line twice, which made the run's citation total (35) disagree with the marks (34). The rerun from 3593384 gave the same answers, citations and retrieved functions on all 20 questions, so Mahad's marks still apply.

**Rejected:** Checking support automatically. It needs each claim to carry its own citations first (see `docs/later.md`).

**Would change our mind:** Citations tied to claims, and an automatic support check that agrees with Mahad's marks on questions he has already marked.

### Answer keys were checked against the code before the run

**Choice:** Before the scored run, Claude read every needed function and compared it with Mahad's answer keys. Three keys (#12, #13, #14) were revised with his approval, and the question file's note records it. Claude didn't read or mark the scored answers.

**Why:** A wrong key makes a right answer look wrong. In #13, for example, the key said the empty session can still be read, but none of the listed functions show that, so no citation could have supported it.

**Rejected:** Running on the keys as written, or having Claude mark the answers.

**Would change our mind:** A second person marking the same answers without seeing the first marks, which would show how much the marks depend on who marks.
