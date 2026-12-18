from pytest import approx

from code_recall.fusion import rrf


def items(fused):
    return [item for item, _ in fused]


def test_one_ranking_keeps_its_order_and_scores_1_over_k_plus_rank():
    fused = rrf([["a", "b", "c"]], k=60)
    assert items(fused) == ["a", "b", "c"]
    assert [score for _, score in fused] == approx([1 / 61, 1 / 62, 1 / 63])


def test_k_is_60_by_default():
    assert rrf([["a"]]) == [("a", approx(1 / 61))]


def test_scores_add_up_across_rankings():
    # a: 1/61 + 1/63, b: 1/62 + 1/61, c: 1/63 + 1/62
    fused = rrf([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert items(fused) == ["b", "a", "c"]
    assert dict(fused) == approx({"a": 1 / 61 + 1 / 63, "b": 1 / 62 + 1 / 61, "c": 1 / 63 + 1 / 62})


def test_an_item_missing_from_a_ranking_gets_nothing_from_it():
    fused = rrf([["a", "b"], ["c"]], k=60)
    assert dict(fused) == approx({"a": 1 / 61, "b": 1 / 62, "c": 1 / 61})


def test_ties_keep_the_order_items_first_appear():
    # a and b both score 1/61 + 1/62.
    assert items(rrf([["a", "b"], ["b", "a"]])) == ["a", "b"]
    assert items(rrf([["b", "a"], ["a", "b"]])) == ["b", "a"]
    # a and c both score 1/61; a appears first, in the first ranking.
    assert items(rrf([["a", "b"], ["c"]])) == ["a", "c", "b"]


def test_a_small_k_rewards_the_very_top_more():
    # x is first in one ranking and last in the other; y is third in both.
    first = ["x", "a", "y", "b", "c", "d", "e", "f", "g", "h"]
    second = ["a", "b", "y", "c", "d", "e", "f", "g", "h", "x"]
    # k=60: x = 1/61 + 1/70 = 0.0307, y = 2/63 = 0.0317, so y is ahead.
    order = items(rrf([first, second], k=60))
    assert order.index("y") < order.index("x")
    # k=1: x = 1/2 + 1/11 = 0.591, y = 2/4 = 0.5, so x is ahead.
    order = items(rrf([first, second], k=1))
    assert order.index("x") < order.index("y")


def test_no_rankings_give_an_empty_list():
    assert rrf([]) == []
