from datetime import UTC, datetime

from code_recall.gitsource import GitRepo
from evals.leak import (
    CUTOFF,
    LAST_NUMBER_BEFORE_CUTOFF,
    commit_time,
    is_after,
    may_have_been_public,
    squashed_pull_request,
)

LATER = datetime(2025, 1, 1, tzinfo=UTC)


def test_committer_time_is_utc_and_ignores_the_author_date(tiny_repo):
    # 20:47:28 at +01:00 is one second after the cutoff in UTC. The tiny repo's
    # author date is always 2001, so this also shows the author date isn't used.
    one_second_after = tiny_repo.commit(
        "Later", {"a.py": "x = 1\n"}, date="2024-11-03T20:47:28+01:00"
    )
    at_cutoff = tiny_repo.commit("At", {"a.py": "x = 2\n"}, date="2024-11-03T20:47:27+01:00")
    repo = GitRepo(tiny_repo.path)

    assert commit_time(repo, one_second_after) == datetime(2024, 11, 3, 19, 47, 28, tzinfo=UTC)
    assert commit_time(repo, at_cutoff) == CUTOFF


def test_author_time_is_read_separately(tiny_repo):
    # The tiny repo always sets the author date to 2001-01-01 UTC.
    commit = tiny_repo.commit("Later", {"a.py": "x = 1\n"}, date="2024-11-03T20:47:28+01:00")
    repo = GitRepo(tiny_repo.path)

    assert commit_time(repo, commit, "author") == datetime(2001, 1, 1, tzinfo=UTC)


def test_only_commits_strictly_later_than_the_cutoff_are_after():
    assert not is_after(CUTOFF)
    assert is_after(datetime(2024, 11, 3, 19, 47, 28, tzinfo=UTC))
    assert not is_after(datetime(2024, 11, 3, 19, 47, 26, tzinfo=UTC))


def test_squashed_pull_request_needs_github_as_committer_and_a_number(tiny_repo):
    squash = tiny_repo.commit(
        "Fix the thing (#6524)", {"a.py": "x = 1\n"}, committer_email="noreply@github.com"
    )
    by_a_person = tiny_repo.commit("Fix the thing (#7000)", {"a.py": "x = 2\n"})
    no_number = tiny_repo.commit(
        "Edit a.py in the browser", {"a.py": "x = 3\n"}, committer_email="noreply@github.com"
    )
    repo = GitRepo(tiny_repo.path)

    assert squashed_pull_request(repo, squash) == 6524
    assert squashed_pull_request(repo, by_a_person) is None
    assert squashed_pull_request(repo, no_number) is None


def test_work_may_have_been_public_if_committed_authored_or_opened_by_the_cutoff():
    assert not may_have_been_public(LATER, LATER, None)
    assert not may_have_been_public(LATER, LATER, LAST_NUMBER_BEFORE_CUTOFF + 1)
    assert may_have_been_public(CUTOFF, LATER, None)  # committed by then
    assert may_have_been_public(LATER, CUTOFF, None)  # authored by then, then rebased
    assert may_have_been_public(LATER, LATER, LAST_NUMBER_BEFORE_CUTOFF)  # opened by then
