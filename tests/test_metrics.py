"""Tests for the two metrics Mahad writes, and for p95."""

import pytest

from evals.metrics import p95, recall_at_k, reciprocal_rank


def test_recall_counts_right_answers_in_the_top_k():
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=2) == 0.5
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=3) == 1.0


def test_recall_is_zero_when_nothing_is_found():
    assert recall_at_k(["x", "y"], {"a"}, k=5) == 0.0
    assert recall_at_k([], {"a"}, k=5) == 0.0


def test_recall_with_k_longer_than_the_list():
    assert recall_at_k(["a"], {"a", "b"}, k=5) == 0.5


def test_recall_counts_a_repeated_id_once():
    # A getter and setter share an ID: two positions, one right answer.
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, k=2) == 0.5
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, k=3) == 1.0


def test_recall_with_three_answers():
    assert recall_at_k(["c", "x", "a"], {"a", "b", "c"}, k=5) == pytest.approx(2 / 3)


def test_reciprocal_rank_uses_the_first_right_answer():
    assert reciprocal_rank(["a", "b"], {"a", "b"}) == 1.0
    assert reciprocal_rank(["x", "b", "a"], {"a", "b"}) == 0.5
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)


def test_reciprocal_rank_is_zero_when_nothing_is_found():
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0
    assert reciprocal_rank([], {"a"}) == 0.0


def test_reciprocal_rank_counts_repeated_ids_as_positions():
    assert reciprocal_rank(["x", "x", "a"], {"a"}) == pytest.approx(1 / 3)


def test_p95():
    assert p95([5.0]) == 5.0
    assert p95(list(range(1, 101))) == 95
    assert p95(list(range(1, 21))) == 19
