import torch
import torch.nn.functional as F
from torch import nn

from gad.models.base import COMMON_SPACE, BaseGADModel
from gad.models.propagate import CSRGraph, edge_spmm, sym_norm


class GCNLayer(nn.Module):
    """H' = D^-1/2 (A+I) D^-1/2 H W + b  (Kipf & Welling). Matches PyG GCNConv."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, graph, edge_weight):
        return edge_spmm(edge_weight, self.lin(x), graph) + self.bias


class GCN(BaseGADModel):
    """Stack of GCN layers (fixed low-pass averaging) + linear scoring head."""

    name = "gcn"

    def __init__(self, in_dim, hidden_dim=64, dropout=0.5, num_layers=2):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * num_layers
        self.convs = nn.ModuleList(GCNLayer(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    @staticmethod
    def search_space():
        return {**COMMON_SPACE, "num_layers": [1, 2, 3]}

    def prepare_graph(self, edge_index, num_nodes):
        ei, w = sym_norm(edge_index, num_nodes, self_loops=True)
        return CSRGraph(ei, num_nodes), w

    def forward(self, x, edge_index, return_aux=False):
        graph, w = self.graph(edge_index, x.size(0))
        h = x
        for conv in self.convs:
            h = F.dropout(h, self.dropout, self.training)
            h = F.relu(conv(h, graph, w))
        emb = h
        logit = self.head(F.dropout(h, self.dropout, self.training)).squeeze(-1)
        return (logit, {"embeddings": emb}) if return_aux else logit
