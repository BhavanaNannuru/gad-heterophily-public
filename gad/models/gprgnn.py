import torch
import torch.nn.functional as F
from torch import nn

from gad.models.base import COMMON_SPACE, BaseGADModel
from gad.models.propagate import CSRGraph, edge_spmm, sym_norm


class GPRGNN(BaseGADModel):
    """GPR-GNN (Chien et al., 2021).

    H0 = ReLU(W1 x);  Z = sum_k gamma_k * A_hat^k H0;  logit = W2 Z
    gamma is learnable and may become negative (-> high-pass filter).

    The original applies W2 before propagation (propagating class logits).
    Because W2 is linear, propagating the hidden layer and applying W2 afterwards
    gives the same function up to the bias term, and gives us a hidden
    embedding Z for the analysis probes.
    """

    name = "gprgnn"

    def __init__(self, in_dim, hidden_dim=64, dropout=0.5, K=10, alpha=0.1, dprate=0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, 1)
        self.K, self.dropout, self.dprate = K, dropout, dprate
        # PPR initialisation
        g = alpha * (1 - alpha) ** torch.arange(K + 1, dtype=torch.float)
        g[-1] = (1 - alpha) ** K
        self.gamma = nn.Parameter(g)

    @staticmethod
    def search_space():
        return {**COMMON_SPACE, "K": [10], "alpha": [0.1, 0.2, 0.5, 0.9], "dprate": [0.0, 0.5]}

    def param_groups(self, weight_decay):
        # as in the official code: no weight decay on the filter coefficients
        rest = [p for n, p in self.named_parameters() if n != "gamma"]
        return [{"params": rest, "weight_decay": weight_decay}, {"params": [self.gamma], "weight_decay": 0.0}]

    def prepare_graph(self, edge_index, num_nodes):
        ei, w = sym_norm(edge_index, num_nodes, self_loops=True)
        return CSRGraph(ei, num_nodes), w

    def forward(self, x, edge_index, return_aux=False):
        graph, w = self.graph(edge_index, x.size(0))
        h = F.dropout(x, self.dropout, self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, self.dropout, self.training)
        h = F.dropout(h, self.dprate, self.training)
        z = self.gamma[0] * h
        for k in range(1, self.K + 1):
            h = edge_spmm(w, h, graph)
            z = z + self.gamma[k] * h
        logit = self.lin2(z).squeeze(-1)
        if return_aux:
            return logit, {"embeddings": z, "gamma": self.gamma.detach().cpu()}
        return logit
