"""Load the CARE-GNN Amazon / YelpChi .mat files into PyG Data objects.

Each .mat file holds:
  features : sparse [N, F]
  label    : [1, N] or [N, 1]
  net_*    : one sparse adjacency per relation
  homo     : all relations merged
"""
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops, to_undirected

from gad.config import RAW_DIR

FILES = {"amazon": "Amazon.mat", "yelpchi": "YelpChi.mat"}
RELATIONS = {
    "amazon": ["net_upu", "net_usu", "net_uvu"],
    "yelpchi": ["net_rur", "net_rtr", "net_rsr"],
}
# CARE-GNN convention: Amazon users 0..3304 are treated as unlabeled and are
# excluded from train/val/test. Verified in the EDA step.
AMAZON_UNLABELED = 3305


def load_mat(name: str, root: Path = RAW_DIR) -> dict:
    path = Path(root) / FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the data download cell first.")
    return sio.loadmat(str(path))


def adj_to_edge_index(adj, num_nodes: int) -> torch.Tensor:
    """Sparse adjacency -> clean edge_index: no self-loops, undirected, no duplicates."""
    coo = sp.coo_matrix(adj)
    ei = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    ei, _ = remove_self_loops(ei)
    ei = to_undirected(ei, num_nodes=num_nodes)  # also sorts + removes duplicates
    return ei


def raw_adj_stats(adj) -> dict:
    """Properties of the raw matrix before cleaning (for EDA)."""
    a = sp.csr_matrix(adj)
    a.data[:] = 1
    asym = (a != a.T).nnz
    return {
        "raw_nnz": int(a.nnz),
        "self_loops": int(a.diagonal().sum()),
        "symmetric": bool(asym == 0),
    }


def load_dataset(name: str, root: Path = RAW_DIR, standardize: bool = True) -> Data:
    if name not in FILES:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(FILES)}")
    mat = load_mat(name, root)

    x = mat["features"]
    x = np.asarray(x.todense() if sp.issparse(x) else x, dtype=np.float32)
    if standardize:
        mu, sd = x.mean(0, keepdims=True), x.std(0, keepdims=True)
        x = (x - mu) / np.where(sd > 0, sd, 1.0)
    y = np.asarray(mat["label"]).reshape(-1).astype(np.int64)
    n = x.shape[0]

    data = Data(x=torch.from_numpy(x), y=torch.from_numpy(y), num_nodes=n)
    data.edge_index = adj_to_edge_index(mat["homo"], n)
    data.rel_edge_index = {r: adj_to_edge_index(mat[r], n) for r in RELATIONS[name]}

    eligible = torch.ones(n, dtype=torch.bool)
    if name == "amazon":
        eligible[:AMAZON_UNLABELED] = False
    data.eligible_mask = eligible
    data.name = name
    return data
