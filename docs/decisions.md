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
