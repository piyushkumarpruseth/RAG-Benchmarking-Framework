import pytest
from src.metrics import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k

def test_precision():
    assert precision_at_k(["a", "x", "b"], ["a", "b"], 3) == pytest.approx(2/3)

def test_recall():
    assert recall_at_k(["a", "x"], ["a", "b"], 2) == pytest.approx(0.5)

def test_reciprocal_rank():
    assert reciprocal_rank(["x", "b"], ["b"]) == pytest.approx(0.5)

def test_ndcg_is_between_zero_and_one():
    score = ndcg_at_k(["x", "a"], ["a"], 2)
    assert 0 <= score <= 1
