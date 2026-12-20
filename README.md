# code-recall

Ask a question in plain English and get back the functions in a Python repo that it's about.

code-recall is an MCP server with two read-only tools, `search_code` and `get_function`, so any assistant that speaks MCP, such as Claude Code, can use it. It also has a small agent that searches more than once, a command that answers questions from the code with citations, and a repeatable test of how well each of them works. **The test is the point of the project.** Similar search tools already exist; this one tries to show honestly how good it is.

## Results

Every question is a real commit message, and the right answers are the functions that commit changed (see [How the test works](#how-the-test-works)). All settings were tuned on **Flask**. **Scrapy** was scored once, after the settings were frozen in the commit tagged `frozen-v1`, and nothing was changed after.

### One search

recall@5 is the share of a question's right answers found in the top 5, averaged over questions.

| recall@5 | Flask, 383 questions | Scrapy, 1,398 questions |
|---|---|---|
| Random order | 2.0% | 0.3% |
| Grep-style: functions ranked by how many question words they contain | 49.9% | 27.5% |
| BM25 over identifiers split into words (strongest baseline) | 63.2% | 40.4% |
| Vector search with [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed) | 51.7% | 47.7% |
| **Combined: BM25 and vector, merged by reciprocal rank fusion** | **64.9%** | **51.4%** |
| Combined minus BM25, with 95% interval | +1.7 [−1.2, +4.6] | +11.0 [+9.1, +12.8] |

- **On Flask, combined search ties BM25.** The interval includes zero, even though every setting was chosen on Flask.
- **On Scrapy, combined search beats BM25 by 11 points,** and the interval is well above zero. Vector search alone also beats BM25 there, after losing to it by 11.5 points on Flask. This test can't say why; one guess is that a Scrapy question has 1,497 functions to choose from on average, against Flask's 318.

| | Flask: names a changed function (80) | doesn't (303) | Scrapy: names a changed function (210) | doesn't (1,188) |
|---|---|---|---|---|
| BM25, recall@5 | 88.9% | 56.4% | 72.5% | 34.7% |
| Combined, recall@5 | 92.2% | 57.7% | 83.5% | 45.7% |

| | Flask MRR | Flask time, p95 | Scrapy MRR | Scrapy time, p95 |
|---|---|---|---|---|
| BM25 | 0.537 | 3.3 ms | 0.371 | 13.7 ms |
| Vector | 0.475 | 130.8 ms | 0.437 | 154.1 ms |
| Combined | 0.563 | 133.2 ms | 0.455 | 253.4 ms |

MRR is mean reciprocal rank. Times are for one search on a laptop CPU, embedding the question included. Combined search's Scrapy time includes occasional pauses that its two parts, timed alone, don't have ([docs/decisions.md](docs/decisions.md)).

### Searching more than once: the agent

One search is a single guess. The agent gets the commit message and tools, and can search, read what it found, and search again, up to 8 tool calls, before it submits up to 5 functions. Three setups use the same local model (Llama 3.1 8B in Ollama), prompt and limits; all three also get `get_function`. Each repo has 100 questions, picked by seed before any run.

| recall@5 | Flask | Scrapy |
|---|---|---|
| Agent with `grep` only | 20.3% | 8.7% |
| Agent with `search_code` only | 52.4% | 41.2% |
| Agent with both | 51.1% | 45.5% |
| One combined search, same questions | 67.5% | 52.7% |
| One BM25 search, same questions | 62.1% | 41.9% |

| Difference in recall@5, 95% interval | Flask | Scrapy |
|---|---|---|
| Agent with `search_code` − one combined search | −15.1 [−22.7, −7.9] | −11.4 [−18.6, −4.7] |
| Agent with both − one combined search | −16.4 [−24.4, −8.5] | −7.2 [−14.0, −0.6] |
| Agent with both − one BM25 search | −11.0 [−19.6, −2.4] | +3.6 [−5.0, +12.0] |
| Agent with `search_code` − agent with `grep` | +32.1 [+20.6, +43.3] | +32.6 [+23.2, +42.2] |

- **The agent doesn't beat one search.** On both repos it finds less than one combined search does.
- **The search tool matters.** Given `search_code` instead of `grep`, the same model finds 32.1 points more on Flask and 32.6 on Scrapy.
- **It costs far more.** An agent run took 86 to 112 seconds on average on Flask and 96 to 167 seconds on Scrapy, against 133 ms (Flask) and 253 ms (Scrapy) at the 95th percentile for one combined search. The laptop went into standby during the Scrapy run: one run crashed and counts as a wrong answer, and another took 6,420 seconds, which raises the 167.
- **Runs vary.** Run twice at temperature 0, 30 Flask questions gave the same answer in only 18 to 23 of 30 runs per setup, so a gap under about 10 points between setups shouldn't be trusted.

### Cited answers

`code-recall ask` retrieves functions and has a local model (Llama 3.1 8B) answer from them alone, citing `path:line`. Code checks that every citation points into a retrieved function. On 20 Flask questions written and marked by hand: 6 of 15 answerable questions were answered correctly and 7 partly, 3 of the 5 questions the code can't answer were refused, and 17 of 34 citations supported their claim. There is no baseline for this part.

Every number in this README comes from a file in [evals/results/](evals/results/) that records the command, date, code-recall commit, target repo commit and model revision. Each choice behind them, with what was rejected and why, is in [docs/decisions.md](docs/decisions.md).

## How the test works

A question is a real commit message, and the right answers are the functions that commit changed. Search runs on the code as it was in the commit's parent, so the change itself is never visible.

- **Which commits count.** Commits from 2015 on, not merges and not by bots, that touch 1 to 3 source files and change or remove 1 to 5 functions that already existed. The subject needs at least 4 words, and commits about typos, formatting, versions, docs, imports, typing and the like are skipped. The full rules are in [CLAUDE.md](CLAUDE.md), under "Test rules".
- **Two repos.** [pallets/flask](https://github.com/pallets/flask) for building and tuning, [scrapy/scrapy](https://github.com/scrapy/scrapy) for the final score only, each pinned to one commit.
- **Scores.** recall@5 is the main score; mean reciprocal rank and 95th percentile search time are reported too. Each result is split into questions whose subject names a changed function and those that don't.
- **Comparisons.** A paired bootstrap over questions (10,000 resamples, fixed seed) gives each difference a 95% interval. If the interval includes zero, the difference isn't shown to be real.
- **Nothing copied in.** The test sets in [evals/testsets/](evals/testsets/) hold commit hashes, file paths and function names only. Messages and code are read from a local clone.

## Limits

- **Grep-style is a single search.** The agent test covers searching several times, but only with this project's own small agent and one 8B model, so it doesn't show that code-recall beats any coding assistant.
- **Commit messages stand in for real questions, and some are vague.** In a hand-marked sample of 50 Flask questions, 11 (22%) couldn't fairly be answered from the subject alone. They stay in the test. A few commits that only change docstrings also get past the skip-word list.
- **The embedding model may have seen both repos in training.** Both are popular public projects. Seeing the code isn't a leak by itself, since that code is what gets searched; remembering which functions a commit message changed would be. On the 356 Scrapy questions committed after CodeRankEmbed's weights were first uploaded (2024-11-03), vector search still beats BM25 on recall@5 by +6.4 points [+1.5, +11.3], against +7.6 [+4.5, +10.7] on the 1,042 before, so memory can't explain its win. Five of the 356 came from pull requests opened before that date and squash-merged after it; leaving them out gives +6.2 [+1.4, +11.1]. On the 59 later questions that name a function its lead is only +1.5 [−6.8, +10.2], so a little help from memory on older questions isn't ruled out. Flask wasn't checked. See [evals/results/scrapy-date-split.json](evals/results/scrapy-date-split.json) and stage 8 in [docs/decisions.md](docs/decisions.md).
- **Settings were chosen on Flask.** Combined search's fusion setting was the best of six tried on Flask's questions, so Flask's numbers flatter it a little. Scrapy is the check.
- **Python only:** functions and methods, parsed with Python's own `ast`. Times come from one laptop CPU.

## Setup

You need git, [Docker](https://docs.docker.com/get-docker/) and [uv](https://docs.astral.sh/uv/). The first run downloads the Python packages and the embedding model (about 0.5 GB). The packages take 1.1 GB once installed on Windows. On Linux the download is over 3 GB, most of it NVIDIA libraries that come with PyTorch and go unused, because code-recall runs on the CPU. Write paths in full.

```bash
git clone https://github.com/mahadaziz/Code-Recall.git code-recall && cd code-recall
docker compose up -d
uv run code-recall index /path/to/your/repo --include src/your_package/
cd /path/to/your/repo && claude mcp add code-recall -- uv run --directory /path/to/code-recall code-recall serve /path/to/your/repo
```

1. Gets the code.
2. Starts Postgres with pgvector. It only listens on `127.0.0.1`.
3. Indexes the `.py` files under the folders you name at the repo's current commit (`--commit` picks another), then embeds each function once on the CPU. A repo the size of Flask takes a few minutes.
4. Adds the server to Claude Code for that repo. The server reads the index only, and serves the commit you indexed. After new commits, run step 3 again.

The server needs several seconds to start while it loads PyTorch and the model, longer the first time. If Claude Code reports that it failed to connect, start Claude Code with `MCP_TIMEOUT=60000` to wait longer.

To ask questions from the command line, install [Ollama](https://ollama.com), run `ollama pull llama3.1:8b`, then `uv run code-recall ask /path/to/your/repo "When is the session cookie set?"`.

## Reproduce the scores

With Postgres running:

```bash
uv run python -m evals.run flask     # one-search results for Flask; clones Flask into data/, about an hour the first time
uv run python -m evals.run scrapy    # the same for Scrapy, about 3 hours
uv run python -m evals.leak          # splits Scrapy's results file at the embedding model's cutoff, in seconds
```

Each command rewrites its file in `evals/results/`, so `git diff evals/results/` shows any difference. Search scores should match exactly; times will differ.

The agent needs Ollama, the model and the search results above:

```bash
ollama pull llama3.1:8b
ollama create llama3.1-agent:8b -f evals/llama3.1-agent.Modelfile
uv run python -m evals.agent flask --run sample --model llama3.1-agent:8b    # about 8 hours on a laptop CPU
```

The agent's results won't match exactly, because its runs vary even at temperature 0.

## Layout

```
src/code_recall/   parsing, git, the index, search, the MCP server, ask, the agent, the CLI
evals/             test set builder, baselines, metrics, runners, test sets and results
tests/             unit tests on tiny repos made in a temp folder
docs/              decisions.md (every choice and why), later.md (ideas not built)
```

`uv run pytest` runs the tests. Those that need Postgres skip if it isn't running, and the embedding tests skip if the model isn't downloaded.
