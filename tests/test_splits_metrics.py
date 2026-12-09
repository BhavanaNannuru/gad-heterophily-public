import numpy as np
import torch
from sklearn.metrics import average_precision_score

from gad.analysis.homophily import class_homophily, node_homophily
from gad.data.splits import make_split
from gad.evaluation.metrics import best_threshold, evaluate, fast_ap, recall_at_k


def test_split_stratified_disjoint():
    y = torch.tensor([1] * 100 + [0] * 900)
    elig = torch.ones(1000, dtype=torch.bool)
    elig[:50] = False
    s = make_split(y, elig, 0.1, seed=3)
    tr, va, te = (set(s[k].tolist()) for k in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te)
    assert tr | va | te == set(range(50, 1000))
    assert len(tr) == len(va)
    assert int(y[s["train"]].sum()) == int(y[s["val"]].sum()) == 5  # 10% of 50 eligible anomalies
    s2 = make_split(y, elig, 0.1, seed=3)
    assert torch.equal(s["train"], s2["train"])


def test_fast_ap_matches_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    s = rng.random(500) + y * 0.3
    assert abs(fast_ap(y, s) - average_precision_score(y, s)) < 1e-9


def test_recall_at_k():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.1, 0.2, 0.3])
    assert recall_at_k(y, s) == 0.5


def test_threshold_and_evaluate():
    y = np.array([0] * 90 + [1] * 10)
    s = np.concatenate([np.linspace(0, 0.5, 90), np.linspace(0.6, 1, 10)])
    assert 0.5 < best_threshold(y, s) <= 0.6
    split = {"val": torch.arange(0, 100, 2), "test": torch.arange(1, 100, 2)}
    m = evaluate(s, y, split)
    assert m["test_auprc"] == 1.0 and m["test_recall"] == 1.0


def test_homophily_hand_graph():
    # path 0-1-2-3, labels 0,0,1,1 -> h = [1, .5, .5, 1]
    ei = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    y = torch.tensor([0, 0, 1, 1])
    assert np.allclose(node_homophily(ei, y, 4), [1, 0.5, 0.5, 1])
    assert class_homophily(ei, y, 4) == {0: 0.75, 1: 0.75}
