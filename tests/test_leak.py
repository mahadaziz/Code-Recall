from datetime import UTC, datetime

from code_recall.gitsource import GitRepo
from evals.leak import CUTOFF, committer_time, is_after


def test_committer_time_is_utc_and_ignores_the_author_date(tiny_repo):
    # 20:47:28 at +01:00 is one second after the cutoff in UTC. The tiny repo's
    # author date is always 2001, so this also shows the author date isn't used.
    one_second_after = tiny_repo.commit(
        "Later", {"a.py": "x = 1\n"}, date="2024-11-03T20:47:28+01:00"
    )
    at_cutoff = tiny_repo.commit("At", {"a.py": "x = 2\n"}, date="2024-11-03T20:47:27+01:00")
    repo = GitRepo(tiny_repo.path)

    assert committer_time(repo, one_second_after) == datetime(2024, 11, 3, 19, 47, 28, tzinfo=UTC)
    assert committer_time(repo, at_cutoff) == CUTOFF


def test_only_commits_strictly_later_than_the_cutoff_are_after():
    assert not is_after(CUTOFF)
    assert is_after(datetime(2024, 11, 3, 19, 47, 28, tzinfo=UTC))
    assert not is_after(datetime(2024, 11, 3, 19, 47, 26, tzinfo=UTC))
