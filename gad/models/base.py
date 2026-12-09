import torch
from torch import nn


class BaseGADModel(nn.Module):
    """Shared contract for every model.

    forward(x, edge_index, return_aux=False)
        -> logits [N]                         (anomaly score = sigmoid(logit))
        -> (logits, aux) if return_aux, aux always has "embeddings" [N, hidden]
    """

    name = "base"

    def __init__(self):
        super().__init__()
        self._graph_cache = None

    @staticmethod
    def search_space() -> dict:
        return {}

    def param_groups(self, weight_decay: float):
        """Optimizer parameter groups; models can exempt parameters from weight decay."""
        return [{"params": list(self.parameters()), "weight_decay": weight_decay}]

    def prepare_graph(self, edge_index: torch.Tensor, num_nodes: int):
        """Model-specific graph preprocessing. Override; result is cached."""
        return edge_index

    def graph(self, edge_index: torch.Tensor, num_nodes: int):
        key = (edge_index.data_ptr(), edge_index.size(1), num_nodes, str(edge_index.device))
        if self._graph_cache is None or self._graph_cache[0] != key:
            self._graph_cache = (key, self.prepare_graph(edge_index, num_nodes))
        return self._graph_cache[1]


# Hyperparameters shared by all models (each model adds its own)
COMMON_SPACE = {
    "lr": [0.01, 0.005, 0.001],
    "weight_decay": [0.0, 5e-5, 5e-4],
    "dropout": [0.0, 0.2, 0.5],
    "hidden_dim": [32, 64],
}
