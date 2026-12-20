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

## Stage 6: Agent (2026-12-19)

Every agent number comes from a file in `evals/results/`, made by `uv run python -m evals.agent flask --run <group> --model <model>`:

- `flask-agent-trial-llama3.1-8b.json`: trial, commit e2add8d, Ollama's own template.
- `flask-agent-trial-llama3.1-agent-8b.json`: trial, commit 7a4c384. The run before lists sent as text is this file at commit cccc8f1.
- `flask-agent-sample-llama3.1-agent-8b.json`: the 100-question sample, commit ca7e8b5.
- `flask-agent-run_twice-llama3.1-agent-8b.json`: the sample's first 30 questions again, commit 8a57d89.
- `flask-agent-failures-llama3.1-agent-8b.json`: 10 failed sample runs, picked by seed and sorted by cause.

`uv run python -m evals.agent flask --pick` chose all questions by seed 0 at commit 714a01d, before any run: 10 for trials, 100 for the sample, and the sample's first 30 for the repeat. No trial question is in the sample.

Results on the 100-question sample (21 name a changed function), all with the same model, prompt and settings:

| | recall@5 | names a function | doesn't | MRR | mean seconds | mean tool calls | no answer |
|---|---|---|---|---|---|---|---|
| Agent with grep | 20.3% | 28.6% | 18.1% | 0.154 | 86.3 | 3.5 | 40 |
| Agent with search_code | 52.4% | 81.0% | 44.9% | 0.480 | 87.0 | 2.1 | 7 |
| Agent with both | 51.1% | 77.4% | 44.1% | 0.460 | 111.7 | 2.9 | 10 |
| One combined search | 67.5% | 91.3% | 61.2% | 0.600 | | | |
| One BM25 search | 62.1% | 87.3% | 55.4% | 0.546 | | | |

**The agent doesn't beat a single search.** Against one BM25 search, the search_code agent is −9.6 points [−18.0, −1.5] and the agent with both tools is −11.0 [−19.6, −2.4]. Against one combined search they are −15.1 [−22.7, −7.9] and −16.4 [−24.4, −8.5]. Both minus search_code alone is −1.3 [−10.8, +7.8], so adding grep shows no difference. Given search_code instead of grep, the agent gains +32.1 points [+20.6, +43.3]. The sample file has no grep-style single-search row. BM25 is the fairer comparison here. Combined search's fusion setting (k=1) was chosen in stage 3 on Flask questions, these 100 included, so on Flask it has a home advantage, while BM25's settings were fixed in advance.

**What it cost.** One combined search's 95th percentile time is 112.7 ms over all 383 Flask questions (`flask-search.json`). An agent run averaged 86 to 112 s on this laptop's CPU, and the 300 sample runs took 7.9 hours. Mean prompt tokens per run, summed over its replies, were 4,470, 3,082 and 5,221, with 167, 161 and 191 output tokens. Runs ended without an answer 40, 7 and 10 times: mostly by repeating an identical call (35, 7 and 8). The sample had no crashes.

**Repeat run.** The first 30 questions, run again with nothing changed at temperature 0 and seed 0, gave the same answer in 23, 19 and 18 of 30 runs for grep, search_code and both. recall@5 moved by +1.7 [−8.3, +11.7], 0.0 [−10.0, +10.0] and −7.3 [−17.3, 0.0] points. Comparing the two files' per-run rows, a question's recall@5 changed on 3, 4 and 3 of the 30. For grep and search_code the changes went both ways and partly cancelled, while all 3 for both went down. One grep run crashed: a reply passed the 1,024-token limit. The bootstrap intervals in this section only cover which questions were drawn, not this run-to-run wobble, so the real uncertainty is wider. A gap smaller than about 10 points between agent setups shouldn't be believed on this sample.

**Ten failures.** Of the 159 sample runs with recall@5 of 0 (grep 77, search_code 41, both 41), ten were picked by seed 0 and read in their traces by Claude. Causes: repeated an identical call 3, submitted the first plausible match without looking further 2, a tool showed a right answer but it submitted others 2, searched with words from its own instructions 1, a vague question that one search also misses 1, and a rejected submission with invalid JSON followed by the call limit 1. Repeating a call was the most common cause among the ten. Across the whole sample it ended 35 grep runs, 7 search_code runs and 8 runs with both, all with no answer. One combined search found at least one right answer, not always all of them, for 8 of the 10.

The three fixes below came from reading trial runs, on 10 questions kept out of the sample. They fit this model's habits, such as sending a list as text, so another model may trip over different plumbing.

### The agent uses llama3.1:8b with our own chat template

**Choice:** The agent runs `llama3.1-agent:8b`, made with `ollama create llama3.1-agent:8b -f evals/llama3.1-agent.Modelfile`. It is the same weights as `llama3.1:8b` with a template that puts the tool list in the system message on every turn. The template also drops Ollama's "Question: " label and the line that tells the model to format an answer after a tool result.

**Why:** Ollama's template for Llama 3.1 shows the tools only when the last message is the user's. After a tool result, it tells the model to answer the user. From the second turn, then, the model could no longer see the tools. A scratch probe, not recorded, compared Ollama's prompt token counts with and without tools and confirmed the list disappeared after a tool result. With Ollama's template, 0 of 30 trial runs submitted an answer. With ours, 3 of 30 did, then 24 of 30 after the change below.

**Rejected:** Switching to a hosted model after the first trial. The failures came from the template, so it wasn't shown that the model couldn't call tools, and a hosted model costs money. Also rejected: repeating the tool list in our own system prompt. The template would still have told the model to answer after each tool result.

**Would change our mind:** Ollama fixing its template, or a hosted-model run showing the 8B is what holds the agent back (see `docs/later.md`).

### A submitted list may arrive as JSON text

**Choice:** `check_submission` reads `functions` as JSON when it arrives as a string, then checks it like any other list.

**Why:** In the second trial, most of the model's `submit_answer` calls sent the list as JSON inside a string. When told this was wrong, the model sent the identical call again, which ends the run. Only 3 of 30 runs submitted. The strings held valid lists, and with this change the same 10 questions gave 24 of 30.

**Rejected:** Rejecting strings and relying on the error message. The model didn't change its call.

**Would change our mind:** Nothing; a model that sends real lists never reaches this code.

### grep shows the path apart from the line number

**Choice:** grep prints each line as `path (qualified name) line N: code`, not `path:N: code`.

**Why:** In the second and third trials, the model copied text like `flask/cli.py:596` into a submission's path, which can never match a function. The qualified name also tells the model which function a line belongs to. The change came after the trials and before the sample, so the sample measures the new format.

**Rejected:** Removing `:N` from submitted paths in `check_submission`. That repairs the answer after the fact, and makes the checker guess.

**Would change our mind:** The model still mixing paths and line numbers in this format.

### Nothing was changed after the sample

**Choice:** The prompt, tools and model stayed as they were for the sample, and the agent's result is reported as it is.

**Why:** A change made after reading the sample's failures would be tuned on the sample. The repeat run also shows one setup moving by up to 7.3 points on 30 questions with nothing changed, so a small improvement couldn't be told from noise on 100 questions.

**Rejected:** Fixing the causes found in the ten failures, for example by answering a repeated call with a warning instead of ending the run, and then running the sample again.

**Would change our mind:** A fresh sample of Flask questions the agent hasn't run on, picked by seed before the change and big enough to show the difference.

## Stage 7: Final score and release (2026-12-19)

### Settings frozen before Scrapy

**Choice:** The settings below were frozen in the commit tagged `frozen-v1`, before anything read Scrapy's history. Until the Scrapy results are recorded, nothing changes under `src/`, in `evals/*.py`, `evals/llama3.1-agent.Modelfile`, `pyproject.toml`, `uv.lock`, or in CLAUDE.md's test rules. Every Scrapy results file comes from the tagged commit, or from a later one that differs from it only in `evals/results/`, `evals/testsets/` and `docs/`. Check with `git diff --stat frozen-v1 -- src evals/*.py evals/*.Modelfile pyproject.toml uv.lock`.

| Part | Frozen setting |
|---|---|
| Test rules | CLAUDE.md's "Test rules", unchanged |
| Keyword search | BM25 with K1 1.2 and B 0.75, query split like code (`search.py`) |
| Vector search | `nomic-ai/CodeRankEmbed` at `3c4b60807d71f79b43f3c4363786d9493691f8b1`, `# path qualname` then the source, cut at 2,048 tokens, exact search |
| Combined search | reciprocal rank fusion with `RRF_K` = 1 |
| Server | `search_code` returns 5 by default (at most 20), with 5-line previews |
| Agent | `llama3.1-agent:8b`, digest `a68dad204117b2a8dd472458fff4ae3157eee96acc679c34f7833d4c3077c601`, built from `evals/llama3.1-agent.Modelfile`, Ollama 0.40.22, temperature 0, seed 0, at most 8 tool calls and 5 picks, 16,384-token context, 1,024 tokens per reply, grep shows 25 lines. Setups grep, search and both, with the prompt used on Flask |
| Scoring | recall@5, MRR and 95th percentile time; paired bootstrap with 10,000 resamples and seed 0; random baseline seed 0; agent sample of 100 picked with seed 0 |
| Software | Python 3.12.6, packages pinned by `uv.lock` |

**Why:** Once Scrapy's score is seen, nothing gets tuned. Writing the values down in a commit made before Scrapy was touched lets anyone check that the final run used them.

**Rejected:** Adding to the skip-word list first, as `docs/later.md` suggested deciding before any final run. Mahad chose to keep the test rules as written. Changing them would rebuild the Flask test set and the agent's sample, so every Flask number, the 8-hour agent run included, would have to be redone. Docs-only questions are listed as a limit instead.

**Kept as is:** The agent's `submit_answer` description and the server's tool descriptions give `Flask.run` as an example of a qualified name. On Scrapy the example comes from another repo. Changing it would make the Flask and Scrapy agents differ, so it stays; `docs/later.md` has the fix.

**The one change before the freeze:** `evals/run.py` now also times vector search's database part without embedding the question, which the stage 3 entry on exact search asked to check on Scrapy. No ranking changes.

**Order after the freeze:**
1. Rerun Flask search with the frozen code. Recall and MRR should equal `flask-search.json`'s from ee7b8c1.
2. Build the Scrapy test set. Before scoring, check how many commits are dropped because a touched file doesn't parse (stage 1's entry).
3. Time 100 Scrapy functions and project the embedding time.
4. Score every search method on every Scrapy question.
5. Pick the agent's questions with seed 0 and run the 100-question sample once. No trial and no second run on Scrapy.

**Would change our mind:** Nothing, for version 1. A bug that makes a Scrapy score wrong, rather than low, gets fixed and rerun once, and both results are reported.

### Scrapy search results, as they are

Numbers come from `evals/results/scrapy-search.json`, produced by `uv run python -m evals.run scrapy` from commit 61a8c43, whose code is the code tagged `frozen-v1`. The Flask numbers next to them come from `evals/results/flask-search.json`, rerun with the same command from 58dc6c8 (the tag itself). That rerun gave the same recall@5 and reciprocal rank as stage 3 on every method and question; only times differ.

The Scrapy test set has 1,398 questions (210 name a changed function), against the prototype's "about 1,390". Only 4 commits were dropped because a touched file doesn't parse as Python 3, so the worry in stage 1's entry on unparseable files didn't come true. A Scrapy question has 1,497 functions to choose from on average, against Flask's 318.

| recall@5 | Flask, all | names a function | doesn't | Scrapy, all | names a function | doesn't |
|---|---|---|---|---|---|---|
| Random | 2.0% | 2.9% | 1.7% | 0.3% | 0.5% | 0.2% |
| Grep-style | 49.9% | 58.4% | 47.7% | 27.5% | 39.7% | 25.4% |
| BM25 | 63.2% | 88.9% | 56.4% | 40.4% | 72.5% | 34.7% |
| Vector | 51.7% | 90.9% | 41.3% | 47.7% | 81.6% | 41.7% |
| Combined | 64.9% | 92.2% | 57.7% | 51.4% | 83.5% | 45.7% |

| Difference in recall@5, 95% interval | Flask, all | Scrapy, all |
|---|---|---|
| Combined − BM25 | +1.7 [−1.2, +4.6] | +11.0 [+9.1, +12.8] |
| Vector − BM25 | −11.5 [−16.5, −6.7] | +7.3 [+4.6, +9.9] |
| Combined − vector | +13.2 [+9.5, +16.9] | +3.7 [+1.9, +5.6] |
| BM25 − grep-style | +13.2 [+8.5, +18.0] | +12.9 [+10.6, +15.2] |

- **Combined search beats BM25 on Scrapy,** with an interval above zero on all three rows. Stage 3 couldn't show this on Flask.
- **Vector search alone beats BM25 on Scrapy,** after losing to it by 11.5 points on Flask. This test can't say why. Two guesses, not checked: with almost five times as many functions per question, shared words single out the right function less often; or the embedding model saw Scrapy's code in training.
- **Every method scores lower on Scrapy.** With almost five times as many functions, even random falls from 2.0% to 0.3%.
- **k=1 was also the best of the six fusion settings on Scrapy** (51.4%, down to 46.9% at k=60). It was chosen on Flask and wasn't changed.
- **MRR** on Scrapy: BM25 0.371, vector 0.437, combined 0.455.
- **Search time,** 95th percentile on all questions: BM25 13.7 ms, vector 154.1 ms, combined 253.4 ms. Combined's median, computed from the file's per-question times, is 128.6 ms. Its 95th percentile is well above BM25's plus vector's on the same question (187.8 ms, the "combined k=1" row), because 84 of the 1,398 searches (counted the same way) had pauses of more than 50 ms that the separate timings don't have. Flask shows no such gap (133.2 against 134.5 ms). A guess, not checked: Python's garbage collector, in an eval process that holds every parsed file of Scrapy's history. The server holds one commit.

### Exact vector search stays, but its database part grew

**Choice:** Keep exact vector search. Stage 3 asked to check the database part on Scrapy, timed without embedding the question.

**Why:** Its 95th percentile is 54.9 ms on Scrapy against 16.8 ms on Flask, about a third of vector search's 154.1 ms; embedding the question is still the larger part. An approximate index covers every commit's vectors while each search wants one commit's, and filtering after an approximate search can drop results.

**Rejected:** An HNSW or IVFFlat index. Not tried; the settings were frozen.

**Would change our mind:** A repo with many thousands of functions per commit, or `EXPLAIN ANALYZE` showing the time is spent comparing vectors rather than joining the tables (see `docs/later.md`).

### Scrapy agent results, as they are

Numbers come from `evals/results/scrapy-agent-sample-llama3.1-agent-8b.json`, produced by `uv run python -m evals.agent scrapy --run sample --model llama3.1-agent:8b` from commit e505368, whose code is the frozen code. `uv run python -m evals.agent scrapy --pick` chose the questions with seed 0 in the same commit, before any run. Only the 100-question sample was run, once; 24 of its questions name a changed function.

| | recall@5 | names a function | doesn't | MRR | mean seconds | p95 seconds | mean tool calls | no answer |
|---|---|---|---|---|---|---|---|---|
| Agent with grep | 8.7% | 20.8% | 4.8% | 0.095 | 95.8 | 187.1 | 3.9 | 42 |
| Agent with search_code | 41.2% | 80.9% | 28.7% | 0.462 | 110.7 | 143.9 | 2.2 | 6 |
| Agent with both | 45.5% | 73.6% | 36.6% | 0.505 | 167.2 | 164.4 | 2.8 | 5 |
| One combined search | 52.7% | 74.7% | 45.7% | 0.514 | | | | |
| One BM25 search | 41.9% | 68.8% | 33.4% | 0.404 | | | | |

**The agent doesn't beat a single search on Scrapy either.** Against one combined search, the search_code agent is −11.4 points [−18.6, −4.7] and the agent with both tools is −7.2 [−14.0, −0.6]. Against one BM25 search they are −0.7 [−9.5, +8.0] and +3.6 [−5.0, +12.0]: a tie, where on Flask both lost to BM25. On Scrapy, combined search's fusion setting has no home advantage, so it is the fairer comparison here. Both minus search_code alone is +4.3 [−2.3, +11.0]. Given search_code instead of grep, the agent gains +32.6 [+23.2, +42.2], close to Flask's +32.1. On the 24 questions that name a function, the search_code agent is +6.2 [−6.2, +20.8] against one combined search; no difference is shown.

**What it cost.** Mean prompt tokens per run were 4,772, 3,288 and 4,589, with 182, 183 and 185 output tokens. The 300 runs took 10.4 hours. Runs ended without an answer 42, 6 and 5 times, mostly by repeating an identical call (37, 5 and 5). Two runs crashed: a grep run whose reply passed the 1,024-token limit, as once on Flask, and a search_code run that timed out while the laptop was in standby (below).

### A run that crashed in standby counts as a wrong answer

**Choice:** The search_code run on question 733309affa crashed with a timeout and counts as a wrong answer, as the frozen rules say for any crash. Mahad chose this.

**Why:** Windows' System log shows the laptop in standby from 00:50:22 to 02:55:13 (Kernel-Power events 506 and 507, local time). The run started at 00:50:12. Its first reply took 121 s for 40 tokens, while the two replies of the same question's grep run, just before, took 6.8 and 9.6 s, and its next request passed the 900 s limit. The cause was the laptop, not the agent, but counting it can only lower our score, by at most one question on one setup. The same question's run with both tools also spanned the standby. It submitted an answer, but took 6,420 s, which raises that setup's mean time to 167.2 s from 104.1 s for the other 99 runs (computed from the file's per-run times); its 95th percentile, 164.4 s, is barely touched.

**Rejected:** Rerunning, once each, every run that overlapped the standby window, picked by time and not by score, and reporting both results.

**Would change our mind:** Nothing for this run. A future long run should keep the laptop awake (see `docs/later.md`).

### CI runs lint and unit tests, and fails a database test instead of skipping it

**Choice:** GitHub Actions runs `ruff check`, `ruff format --check` and `pytest` on every push and pull request, with Postgres and pgvector as a service. On CI, where GitHub sets `CI=true`, the `db` fixture raises instead of skipping when it can't connect. The embedding tests still skip, because the model isn't downloaded there.

**Why:** Stage 2's entry on database tests asked for it: on CI, a skip would hide a broken database service. The model is 523 MB, and the plan asks for no download in CI.

**Rejected:** Skipping database tests on CI too, or downloading the model in CI.

**Would change our mind:** A smaller embedding model that a test could download quickly, or CI caching the model.

### The README was checked on a fresh clone, with an empty database

**Choice:** On 2026-12-20, the README was followed on a new clone from GitHub at commit 9a6ae16, in an empty folder with a new database volume, rather than in the working copy.

**Why:** The working copy has an index, a virtual environment and files git ignores, any of which could hide a missing step. The working copy's database was stopped during the check, so the new one held only what the README's commands put in it.

**What was run, in order:**
1. `git clone`, then `docker compose up -d`, which made a new container and volume.
2. `uv run code-recall index` on a separate Flask clone at the pinned commit, with `--include src/flask/`: 359 functions in 5 min 5 s, including creating the virtual environment.
3. `claude mcp add` in the Flask clone. `claude mcp list` showed the server connected, and it was removed afterwards. A script that starts the server with the same command over stdio connected after 13.7 s; `search_code` put `SecureCookieSessionInterface.save_session` in the top 3, and `get_function` returned the top hit's source.
4. `code-recall ask` gave a cited answer in 1 min 36 s.
5. `CI=true uv run pytest`: 154 passed.
6. `uv run python -m evals.run flask` took 64 minutes. On all 383 questions and all 11 methods in the file, recall@5 and reciprocal rank equal the committed `flask-search.json`'s. `git diff evals/results/` showed only the date, the commit, the number of functions embedded, and times.

**Not checked:** This laptop's caches were warm. uv's packages, the embedding model and Ollama's model were already downloaded, so the first-run downloads the README describes weren't tested, and step 2's time leaves them out. Scrapy's search run and the agent run weren't repeated from the fresh clone. The clone used Mahad's GitHub login, because the repo is private. Separately, Claude Code once failed to connect to the working copy's server within its default 30 s, while the fresh clone's database was running in its place on the same port; the cause wasn't found. With the database back up, the same command connected after 18.8 s. The README's `MCP_TIMEOUT` note covers a slow start.

**Fixed after the check:** The README said the packages take "a few GB, mostly PyTorch". The fresh clone's environment is 1.1 GB on Windows, 576 MB of it PyTorch. On Linux, CI's log shows at least 3,127 MiB downloaded, 2,465 MiB of it NVIDIA libraries and `triton` that code-recall never uses, because `embed.py` runs the model on the CPU. The README now says so, and `docs/later.md` has the fix.

**Rejected:** A clean virtual machine or a second computer, which would also test the downloads. Not done in this stage.

**Would change our mind:** Someone following the README on another machine and getting stuck at a step.

## Stage 8: Did the embedding model learn Scrapy's history? (2026-12-20)

### The cutoff and the minimum, fixed before counting

**Choice:** A Scrapy question is "after" if its commit's committer date is later than 2024-11-03 19:47:27 UTC, when CodeRankEmbed's weights were first uploaded to Hugging Face. The split goes ahead only if at least 100 questions are after. This entry was committed before the questions were counted and before any split score was computed. Mahad agreed both numbers.

**Where the dates come from:**
- **2024-11-03 19:47:27 UTC.** Commit `236e7f021aa50ab68f37233f9dcfd54456056b79` of `nomic-ai/CodeRankEmbed`, "Upload folder using huggingface_hub", in `https://huggingface.co/api/models/nomic-ai/CodeRankEmbed/commits/main`. `https://huggingface.co/api/models/nomic-ai/CodeRankEmbed/tree/<revision>` gives `model.safetensors` the same SHA-256, `827529bcd58aef0d9082e66eeff7e7d53a02f62bd005f841a26b3d3e2fb17ebe` (546,938,168 bytes), at that commit and at the pinned revision, and the file the code loads from the local cache has the same hash. Weights that existed then can't have learned anything later.
- **2025-06-24 01:59:48 UTC.** The pinned revision `3c4b60807d71f79b43f3c4363786d9493691f8b1` itself, "add citation". Commits after the upload changed the README, the license and `config.json`, not the weights. It is a hard bound too, but almost 8 months later.
- **No documented training cutoff.** The model card and the paper (arXiv 2412.01007, section 4.1.1) say the model was fine-tuned on CoRNStack, built from `bigcode/the-stack-v2-dedup`, starting from `Snowflake/snowflake-arctic-embed-m-long`. The Stack v2 uses the 2023-09-06 version of the Software Heritage graph dataset (StarCoder2 paper, arXiv 2402.19173, "Extracting repositories"). It holds files, not commit messages. The base model was uploaded on 2024-04-12 (`https://huggingface.co/api/models/Snowflake/snowflake-arctic-embed-m-long`); its web training data has no stated date.

**Why the weights date:** It is as certain as the revision date and lets more questions count as after. A documented date would let in more still, but it relies on the documentation naming every source, and the base model's data has no date. The committer date changes whenever a commit is rewritten, so a commit object dated after the cutoff was made after it. That doesn't make the work new. A pull request merged with a merge commit keeps its commits' own dates, so work written before the cutoff counts as before. GitHub's squash merge gives the commit new author and committer dates, so a pull request opened before the cutoff can become a question dated after it. *Corrected after the result was in:* this entry first said that any doubt keeps a question out of the after group. That holds for merge commits but not for squash merges; see the corrected split below.

**Why 100:** Flask's per-question differences in recall@5, vector minus BM25, have a standard deviation of 0.485 (from `flask-search.json`). Scrapy's published interval, +7.3 [+4.6, +9.9] over 1,398 questions, implies about 0.5. With 100 questions the 95% interval is about ±10 points. The two cases to tell apart are Scrapy overall, +7.3, and Flask, −11.5, about 19 points apart, which ±10 can just separate. At 100, a true +7.3 would likely still come out with an interval that includes zero. A fall toward Flask's −11.5 is what the split can show.

**Also fixed now:**
- One split only. The 2023-09-06 date is reported, not used to split again.
- On each part: vector − BM25 and combined − BM25 recall@5, with `paired_bootstrap` from `evals/metrics.py`, 10,000 resamples, seed 0, over `per_question` in `evals/results/scrapy-search.json` as it is.
- How to read it: an after interval for vector − BM25 above zero means memory of commit messages can't explain vector search's win. One below zero fits memory, but doesn't prove it, because later commits differ in other ways: Scrapy has more functions at later commits, which the stage 7 entry guessed may hurt BM25. One that includes zero settles nothing.

**Rejected:** Splitting at the revision date, which has fewer after questions for the same certainty. Splitting at 2023-09-06, which isn't a hard bound. Choosing the minimum after counting.

**Would change our mind:** Nothing, once the count is known. Before that, finding that the weights at the pinned revision differ from the 2024-11-03 upload.

### Vector search still beats BM25 on questions the model can't have seen

**Result:** 356 of Scrapy's 1,398 questions were committed after the cutoff, from 2024-11-05 to 2026-12-16; 1,042 were before. Committer times were read from the commit objects with `git cat-file`, and `git log`'s committer dates agree on every question. From `uv run python -m evals.leak`, in `evals/results/scrapy-date-split.json`:

| Recall@5 | Before, 1,042 | After, 356 |
|---|---|---|
| BM25 | 41.5% | 37.3% |
| Vector | 49.0% | 43.7% |
| Combined | 53.3% | 46.0% |

| Difference in recall@5, 95% interval | Before | After |
|---|---|---|
| Vector − BM25, all | +7.6 [+4.5, +10.7] | +6.4 [+1.5, +11.3] |
| Vector − BM25, names a function (151 / 59) | +12.1 [+6.3, +18.2] | +1.5 [−6.8, +10.2] |
| Vector − BM25, doesn't (891 / 297) | +6.8 [+3.2, +10.3] | +7.4 [+1.7, +12.9] |
| Combined − BM25, all | +11.8 [+9.7, +13.9] | +8.7 [+5.2, +12.2] |
| Combined − BM25, names a function | +13.0 [+7.9, +18.4] | +6.0 [−0.2, +13.1] |
| Combined − BM25, doesn't | +11.6 [+9.3, +13.9] | +9.2 [+5.2, +13.2] |

**What it means, by the reading fixed beforehand:** On questions committed after the model's weights existed, vector search beats BM25 by +6.4 points, with an interval above zero. Memory of commit messages can't explain vector search's win on Scrapy. With 356 questions instead of the minimum 100, the after interval is about ±5 points, not ±10. Five of the 356 came from pull requests opened before the cutoff, so the model could in principle have seen them. The corrected split below leaves them out and gets +6.2 [+1.4, +11.1].

**What doesn't favour us:**
- On questions that name a function, vector's lead over BM25 is +12.1 before the cutoff and +1.5 after, an interval that includes zero, on 59 questions.
- Combined's lead over BM25 is smaller after the cutoff in all three rows.
- Neither was the test fixed beforehand, and no interval was computed for before minus after, so this doesn't show that the parts differ. It doesn't rule out memory helping a little on the earlier questions either, above all those that name a function.
- Every method, BM25 included, scores lower after the cutoff than before.

**What it doesn't show:** The model may have seen Scrapy's code before the cutoff, and the functions searched for later questions may include code that existed then. By this test's definition that isn't a leak, since that code is what gets searched. Why vector search beats BM25 on Scrapy but loses on Flask stays open.

**Would change our mind:** A grouped bootstrap (see `docs/later.md`) that widens the after interval for vector − BM25 to include zero. Evidence that the weights at the pinned revision aren't the 2024-11-03 upload.

### A corrected split, chosen after seeing the scores

**Choice:** A second split is reported next to the fixed one. In it, a question counts as after only if it was committed and authored after the cutoff, and isn't a GitHub squash merge of a pull request opened by the cutoff. The other questions count as before, because their work may have been public by then. The fixed split stays the headline. Mahad chose this after the problem below was found, which was after the fixed split's scores had been seen.

**Why:** GitHub's squash merge gives the commit new dates, the author date included. All 442 squash-merged questions have an author date within a minute of their committer date (computed from the file's per-question dates). So neither date shows when a pull request was opened, but its number does: issues and pull requests share one numbering, handed out in order. GitHub's search API, queried on 2026-12-20, gives #6524, a pull request opened 2024-11-02 20:02 UTC, as the last issue or pull request opened before the cutoff, and #6525, an issue opened 2024-11-04, as the first after it. Of the 356 after questions, 0 were authored on or before the cutoff and 329 are squash merges. 5 of those came from pull requests opened before the cutoff, numbered #2746, #3426, #4731, #6151 and #6164.

**Result:** From `uv run python -m evals.leak`, in `evals/results/scrapy-date-split.json` under `corrected`. The 5 questions move from after to before, giving 1,047 before and 351 after. All 5 are questions that don't name a function.

| Difference in recall@5, 95% interval | Fixed, after (356) | Corrected, after (351) |
|---|---|---|
| Vector − BM25, all | +6.4 [+1.5, +11.3] | +6.2 [+1.4, +11.1] |
| Vector − BM25, names a function (59) | +1.5 [−6.8, +10.2] | +1.5 [−6.8, +10.2] |
| Vector − BM25, doesn't | +7.4 [+1.7, +12.9] | +7.1 [+1.4, +12.9] |
| Combined − BM25, all | +8.7 [+5.2, +12.2] | +8.5 [+5.0, +12.1] |
| Combined − BM25, names a function (59) | +6.0 [−0.2, +13.1] | +6.0 [−0.2, +13.1] |
| Combined − BM25, doesn't | +9.2 [+5.2, +13.2] | +9.0 [+4.9, +13.2] |

On the corrected before part, vector − BM25 is +7.6 [+4.6, +10.7] and combined − BM25 is +11.8 [+9.7, +13.9].

**What it means:** The conclusion holds. On questions whose work can't have been public before the weights existed, vector search beats BM25 by +6.2 points, with an interval above zero. Because the rule was chosen after the scores were seen, this is a check on the fixed result, not a new test.

**Not checked:** Work can be public before its pull request is opened, for example on a contributor's fork.

**Rejected:** Dropping the 5 questions rather than moving them to before: before means "may have been public", which fits them. Replacing the fixed split with the corrected one, which would hide that the rule changed after the scores were seen. Looking up each pull request's opening date, when two searches for the numbering boundary give the same answer.

**Would change our mind:** Evidence that GitHub's numbering isn't in the order of opening, or that many after questions were public on forks before their pull requests were opened.
