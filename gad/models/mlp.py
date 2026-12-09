import torch.nn.functional as F
from torch import nn

from gad.models.base import COMMON_SPACE, BaseGADModel


class MLP(BaseGADModel):
    """Feature-only baseline: ignores edges entirely."""

    name = "mlp"

    def __init__(self, in_dim, hidden_dim=64, dropout=0.5, num_layers=2):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.head = nn.Linear(hidden_dim if num_layers > 1 else in_dim, 1)
        self.dropout = dropout

    @staticmethod
    def search_space():
        return {**COMMON_SPACE, "num_layers": [2, 3]}

    def forward(self, x, edge_index, return_aux=False):
        h = x
        for lin in self.layers:
            h = F.dropout(h, self.dropout, self.training)
            h = F.relu(lin(h))
        emb = h
        logit = self.head(F.dropout(h, self.dropout, self.training)).squeeze(-1)
        return (logit, {"embeddings": emb}) if return_aux else logit
