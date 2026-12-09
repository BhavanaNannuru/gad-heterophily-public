"""From-scratch layers vs PyG reference implementations + gradient checks."""
import pytest
import torch
from torch_geometric.nn import FAConv, GCNConv
from torch_geometric.utils import to_undirected

from gad.models import MODELS, build_model
from gad.models.fagcn import FALayer, FAGCN
from gad.models.gcn import GCNLayer
from gad.models.propagate import CSRGraph, degree, edge_spmm, sym_norm


def toy_graph(n=30, e=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n, (2, e), generator=g)
    ei = ei[:, ei[0] != ei[1]]
    return to_undirected(ei, num_nodes=n)


def test_edge_spmm_matches_dense():
    n, ei = 30, toy_graph()
    w = torch.rand(ei.size(1), dtype=torch.double)
    x = torch.randn(n, 5, dtype=torch.double)
    A = torch.zeros(n, n, dtype=torch.double)
    A[ei[1], ei[0]] = w  # out[i] = sum_j A[i, j] x[j]
    assert torch.allclose(edge_spmm(w, x, CSRGraph(ei, n)), A @ x)


def test_edge_spmm_gradcheck():
    n, ei = 12, toy_graph(12, 30)
    w = torch.rand(ei.size(1), dtype=torch.double, requires_grad=True)
    x = torch.randn(n, 3, dtype=torch.double, requires_grad=True)
    g = CSRGraph(ei, n)
    assert torch.autograd.gradcheck(lambda w, x: edge_spmm(w, x, g), (w, x))


def test_gcn_layer_matches_pyg():
    torch.manual_seed(0)
    n, ei = 30, toy_graph()
    x = torch.randn(n, 8)
    ref = GCNConv(8, 4)
    mine = GCNLayer(8, 4)
    mine.lin.weight.data.copy_(ref.lin.weight.data)
    mine.bias.data.copy_(ref.bias.data)
    e2, w = sym_norm(ei, n, self_loops=True)
    assert torch.allclose(mine(x, CSRGraph(e2, n), w), ref(x, ei), atol=1e-5)


def test_fa_layer_matches_pyg():
    torch.manual_seed(0)
    n, ei = 30, toy_graph()
    x, x0 = torch.randn(n, 8), torch.randn(n, 8)
    eps = 0.3
    ref = FAConv(8, eps=eps, dropout=0.0, add_self_loops=False).eval()
    mine = FALayer(8).eval()
    # PyG: alpha_ij = tanh(att_l(x_j) + att_r(x_i));  mine: att_src(x_j) + att_dst(x_i)
    mine.att_src.weight.data.copy_(ref.att_l.weight.data)
    mine.att_dst.weight.data.copy_(ref.att_r.weight.data)
    b = sum(l.bias.data for l in (ref.att_l, ref.att_r) if getattr(l, "bias", None) is not None)
    mine.att_dst.bias.data.copy_(b if torch.is_tensor(b) else torch.zeros(1))
    d = degree(ei[1], n).clamp(min=1).pow(-0.5)
    out, _ = mine(x, CSRGraph(ei, n), d[ei[0]] * d[ei[1]])
    assert torch.allclose(out + eps * x0, ref(x, x0, ei), atol=1e-5)


@pytest.mark.parametrize("name", list(MODELS))
def test_models_forward_backward(name):
    torch.manual_seed(0)
    n, ei = 30, toy_graph()
    x = torch.randn(n, 8)
    hp = {k: v[0] for k, v in MODELS[name].search_space().items()}
    hp["hidden_dim"] = 16
    m = build_model(name, 8, hp)
    logit, aux = m(x, ei, return_aux=True)
    assert logit.shape == (n,) and aux["embeddings"].shape == (n, 16)
    logit.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_fagcn_alpha_range():
    n, ei = 30, toy_graph()
    m = FAGCN(8, hidden_dim=16, num_layers=2)
    _, aux = m(torch.randn(n, 8), ei, return_aux=True)
    assert len(aux["alpha"]) == 2
    assert all(a.shape == (ei.size(1),) and a.abs().max() <= 1 for a in aux["alpha"])
