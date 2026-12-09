"""Fast edge-weighted propagation via sparse CSR matrix multiplication.

out[i] = sum_{(j -> i) in E} w_ij * x[j]        (out = A x, A[i, j] = w_ij)

Convention (same as PyG): edge_index[0] = source j, edge_index[1] = target i.

The sparsity pattern is fixed per graph, so CSRGraph precomputes the row
pointers and edge permutations for A (rows = targets) and A^T (rows = sources)
once. Each call only permutes the edge weights, then cuSPARSE does the work.

Backward:
  dL/dx   = A^T g                                  (sparse matmul)
  dL/dw_e = <g[dst_e], x[src_e]>                   (only if w needs grad, e.g. FAGCN)
"""
import torch

CHUNK = 2_000_000


def degree(index: torch.Tensor, num_nodes: int, dtype=torch.float) -> torch.Tensor:
    out = torch.zeros(num_nodes, dtype=dtype, device=index.device)
    return out.index_add_(0, index, torch.ones_like(index, dtype=dtype))


def _crow(rows: torch.Tensor, num_nodes: int) -> torch.Tensor:
    crow = torch.zeros(num_nodes + 1, dtype=torch.long, device=rows.device)
    crow[1:] = torch.cumsum(torch.bincount(rows, minlength=num_nodes), 0)
    return crow


class CSRGraph:
    """Fixed sparsity pattern of a graph, ready for fast weighted SpMM."""

    def __init__(self, edge_index: torch.Tensor, num_nodes: int):
        src, dst = edge_index
        n = num_nodes
        self.n, self.src, self.dst = n, src, dst
        self.num_edges = src.numel()
        self.perm = torch.argsort(dst * n + src)       # A: rows = targets
        self.crow, self.col = _crow(dst, n), src[self.perm]
        self.perm_t = torch.argsort(src * n + dst)     # A^T: rows = sources
        self.crow_t, self.col_t = _crow(src, n), dst[self.perm_t]

    @property
    def edge_index(self):
        return torch.stack([self.src, self.dst])

    def matrix(self, w: torch.Tensor, transpose: bool = False) -> torch.Tensor:
        if transpose:
            return torch.sparse_csr_tensor(self.crow_t, self.col_t, w[self.perm_t], (self.n, self.n))
        return torch.sparse_csr_tensor(self.crow, self.col, w[self.perm], (self.n, self.n))


class _SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, x, graph):
        ctx.save_for_backward(w, x)
        ctx.graph = graph
        return graph.matrix(w) @ x

    @staticmethod
    def backward(ctx, grad_out):
        w, x = ctx.saved_tensors
        g = ctx.graph
        grad_out = grad_out.contiguous()
        grad_w = grad_x = None
        if ctx.needs_input_grad[1]:
            grad_x = g.matrix(w, transpose=True) @ grad_out
        if ctx.needs_input_grad[0]:
            grad_w = torch.empty_like(w)
            for s in range(0, g.num_edges, CHUNK):
                e = slice(s, s + CHUNK)
                grad_w[e] = (grad_out[g.dst[e]] * x[g.src[e]]).sum(1)
        return grad_w, grad_x, None


def edge_spmm(w: torch.Tensor, x: torch.Tensor, graph: CSRGraph) -> torch.Tensor:
    return _SpMM.apply(w, x.contiguous(), graph)


def sym_norm(edge_index: torch.Tensor, num_nodes: int, self_loops: bool):
    """GCN normalisation D^-1/2 (A [+ I]) D^-1/2. Returns (edge_index, edge_weight)."""
    if self_loops:
        loop = torch.arange(num_nodes, device=edge_index.device)
        edge_index = torch.cat([edge_index, torch.stack([loop, loop])], dim=1)
    deg = degree(edge_index[1], num_nodes)
    dis = deg.pow(-0.5)
    dis[torch.isinf(dis)] = 0
    w = dis[edge_index[0]] * dis[edge_index[1]]
    return edge_index, w
