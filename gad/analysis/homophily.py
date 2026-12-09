"""Label-homophily measures. Convention: edge_index[0] = source j, [1] = target i."""
import numpy as np
import torch

from gad.models.propagate import degree


def node_homophily(edge_index: torch.Tensor, y: torch.Tensor, num_nodes: int) -> np.ndarray:
    """h(v) = share of v's neighbours with the same label as v (NaN if isolated)."""
    src, dst = edge_index
    same = (y[src] == y[dst]).float()
    num = torch.zeros(num_nodes).index_add_(0, dst, same)
    deg = degree(dst, num_nodes)
    h = (num / deg.clamp(min=1)).numpy()
    h[deg.numpy() == 0] = np.nan
    return h


def anomalous_neighbor_share(edge_index, y, num_nodes) -> np.ndarray:
    src, dst = edge_index
    num = torch.zeros(num_nodes).index_add_(0, dst, y[src].float())
    deg = degree(dst, num_nodes)
    out = (num / deg.clamp(min=1)).numpy()
    out[deg.numpy() == 0] = np.nan
    return out


def edge_homophily(edge_index, y) -> float:
    src, dst = edge_index
    return float((y[src] == y[dst]).float().mean())


def class_homophily(edge_index, y, num_nodes, mask=None) -> dict:
    """Mean node homophily per class, over nodes in `mask` (default: all)."""
    h = node_homophily(edge_index, y, num_nodes)
    y_np = y.numpy()
    m = np.ones(num_nodes, bool) if mask is None else mask.numpy()
    return {int(c): float(np.nanmean(h[m & (y_np == c)])) for c in np.unique(y_np[m])}
