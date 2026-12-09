import torch
import torch.nn.functional as F
from torch import nn

from gad.models.base import COMMON_SPACE, BaseGADModel
from gad.models.propagate import CSRGraph, degree, edge_spmm


class FALayer(nn.Module):
    """One FAGCN layer (Bo et al., 2021), without the eps residual.

    alpha_ij = tanh(g^T [h_i || h_j])  in (-1, 1)
    out_i    = sum_j alpha_ij / sqrt(d_i d_j) * h_j

    alpha > 0 -> low-pass (add neighbour), alpha < 0 -> high-pass (subtract).
    g^T [h_i || h_j] is split into att_dst(h_i) + att_src(h_j) so it is computed
    per node and only gathered per edge (no [E, 2*hidden] tensor).
    """

    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.att_dst = nn.Linear(dim, 1, bias=True)
        self.att_src = nn.Linear(dim, 1, bias=False)
        self.dropout = dropout
        nn.init.xavier_normal_(self.att_dst.weight, gain=1.414)
        nn.init.xavier_normal_(self.att_src.weight, gain=1.414)
        nn.init.zeros_(self.att_dst.bias)

    def forward(self, h, graph, norm):
        src, dst = graph.src, graph.dst
        a = self.att_dst(h).squeeze(-1)[dst] + self.att_src(h).squeeze(-1)[src]
        alpha = torch.tanh(a)
        coef = F.dropout(alpha * norm, self.dropout, self.training)
        return edge_spmm(coef, h, graph), alpha


class FAGCN(BaseGADModel):
    """h0 = ReLU(W1 x);  h <- FALayer(h) + eps * h0 (L times);  logit = W2 h."""

    name = "fagcn"

    def __init__(self, in_dim, hidden_dim=64, dropout=0.5, num_layers=2, eps=0.3):
        super().__init__()
        self.t1 = nn.Linear(in_dim, hidden_dim)
        self.t2 = nn.Linear(hidden_dim, 1)
        self.layers = nn.ModuleList(FALayer(hidden_dim, dropout) for _ in range(num_layers))
        self.eps, self.dropout = eps, dropout
        nn.init.xavier_normal_(self.t1.weight, gain=1.414)
        nn.init.xavier_normal_(self.t2.weight, gain=1.414)

    @staticmethod
    def search_space():
        return {**COMMON_SPACE, "num_layers": [1, 2, 3, 4], "eps": [0.1, 0.2, 0.3, 0.5]}

    def prepare_graph(self, edge_index, num_nodes):
        # no self-loops: the eps * h0 residual plays that role
        d = degree(edge_index[1], num_nodes).clamp(min=1).pow(-0.5)
        return CSRGraph(edge_index, num_nodes), d[edge_index[0]] * d[edge_index[1]]

    def forward(self, x, edge_index, return_aux=False):
        graph, norm = self.graph(edge_index, x.size(0))
        h = F.dropout(x, self.dropout, self.training)
        h = F.relu(self.t1(h))
        h = F.dropout(h, self.dropout, self.training)
        h0 = h
        alphas = []
        for layer in self.layers:
            out, alpha = layer(h, graph, norm)
            h = out + self.eps * h0
            if return_aux:
                alphas.append(alpha.detach().cpu())
        emb = h
        logit = self.t2(h).squeeze(-1)
        return (logit, {"embeddings": emb, "alpha": alphas}) if return_aux else logit
