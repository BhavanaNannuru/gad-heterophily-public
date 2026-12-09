"""Mechanism probes on the trained eval models.

1. FAGCN alpha by edge type. alpha_ij is the coefficient target i applies to
   source j. Types (target<-source): A<-N, N<-A, N<-N, A<-A. The mechanism
   predicts negative alpha (high-pass) on A<-N edges.
2. GPR-GNN learned gamma_k (filter shape). Alternating / negative -> high-pass.
3. Embedding dilution: cosine(emb_v, mean of neighbours' emb) per node.
   Higher = node looks more like its neighbourhood. Compared with raw features.

python -m gad.analysis.probes
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from gad import config as C
from gad.analysis.results import FIG_DIR, OUT_DIR, load_runs
from gad.data.loaders import load_dataset
from gad.models import build_model
from gad.models.propagate import CSRGraph, degree, edge_spmm
from gad.utils import get_device

EDGE_TYPES = {"A<-N": (1, 0), "N<-A": (0, 1), "N<-N": (0, 0), "A<-A": (1, 1)}


def neighbour_cosine(h, edge_index, n):
    deg = degree(edge_index[1], n).clamp(min=1)
    w = torch.ones(edge_index.size(1), device=h.device)
    nb = edge_spmm(w, h, CSRGraph(edge_index, n)) / deg.unsqueeze(1)
    return F.cosine_similarity(h, nb, dim=1).cpu().numpy()


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    runs = load_runs("eval")
    alpha_rows, gamma_rows, dil_rows = [], [], []
    alpha_examples = {}

    for ds in C.DATASETS:
        dr = runs[runs.dataset == ds]
        if not len(dr):
            continue
        data = load_dataset(ds)
        x, ei = data.x.to(device), data.edge_index.to(device)
        n = data.num_nodes
        y = data.y.numpy()
        elig = data.eligible_mask.numpy()
        src, dst = data.edge_index.numpy()
        both_elig = elig[src] & elig[dst]
        anom, norm = elig & (y == 1), elig & (y == 0)

        cos_x = neighbour_cosine(x, ei, n)
        dil_rows.append(dict(dataset=ds, rate=np.nan, seed=np.nan, model="input_features",
                             cos_anom=np.nanmean(cos_x[anom]), cos_norm=np.nanmean(cos_x[norm])))

        for r in dr.itertuples():
            hp = json.loads(r.hparams)
            model = build_model(r.model, data.x.size(1), hp).to(device)
            model.load_state_dict(torch.load(f"{r.run_dir}/model.pt", map_location=device))
            model.eval()
            _, aux = model(x, ei, return_aux=True)
            cos = neighbour_cosine(aux["embeddings"], ei, n)
            dil_rows.append(dict(dataset=ds, rate=r.rate, seed=r.seed, model=r.model,
                                 cos_anom=np.nanmean(cos[anom]), cos_norm=np.nanmean(cos[norm])))

            if r.model == "fagcn":
                for layer, a in enumerate(aux["alpha"]):
                    a = a.numpy()
                    for name, (yt, ys) in EDGE_TYPES.items():
                        m = both_elig & (y[dst] == yt) & (y[src] == ys)
                        if m.any():
                            alpha_rows.append(dict(dataset=ds, rate=r.rate, seed=r.seed, layer=layer + 1,
                                                   edge_type=name, mean_alpha=a[m].mean(),
                                                   frac_negative=(a[m] < 0).mean(), n_edges=int(m.sum())))
                    if layer == 0 and abs(r.rate - 0.10) < 1e-9 and r.seed == C.EVAL_SEEDS[0]:
                        alpha_examples[ds] = {k: a[both_elig & (y[dst] == yt) & (y[src] == ys)]
                                              for k, (yt, ys) in EDGE_TYPES.items()}
            if r.model == "gprgnn":
                for k, g in enumerate(aux["gamma"].numpy()):
                    gamma_rows.append(dict(dataset=ds, rate=r.rate, seed=r.seed, k=k, gamma=g))
            del model, aux
            if device.type == "cuda":
                torch.cuda.empty_cache()

    alpha, gamma, dil = pd.DataFrame(alpha_rows), pd.DataFrame(gamma_rows), pd.DataFrame(dil_rows)
    alpha.to_csv(OUT_DIR / "fagcn_alpha.csv", index=False)
    gamma.to_csv(OUT_DIR / "gpr_gamma.csv", index=False)
    dil.to_csv(OUT_DIR / "dilution.csv", index=False)
    pd.set_option("display.width", 200)

    if len(alpha):
        print("\n=== FAGCN alpha by edge type (target<-source), mean over seeds ===")
        t = alpha.groupby(["dataset", "rate", "layer", "edge_type"])[["mean_alpha", "frac_negative"]].mean()
        print(t.unstack("edge_type").round(3).to_string())
    if len(gamma):
        print("\n=== GPR-GNN learned gamma_k, mean over seeds ===")
        print(gamma.groupby(["dataset", "rate", "k"])["gamma"].mean().unstack("k").round(3).to_string())
    print("\n=== embedding dilution: cosine(node, neighbour mean); anomalies vs normals ===")
    d = dil.groupby(["dataset", "rate", "model"], dropna=False)[["cos_anom", "cos_norm"]].mean()
    d["gap"] = d["cos_norm"] - d["cos_anom"]
    print(d.round(3).to_string())

    # figures
    if alpha_examples:
        fig, axes = plt.subplots(1, len(alpha_examples), figsize=(5.5 * len(alpha_examples), 3.4))
        axes = np.atleast_1d(axes)
        for ax, (ds, ex) in zip(axes, alpha_examples.items()):
            for k in ["N<-N", "A<-N"]:
                if len(ex[k]):
                    ax.hist(ex[k], bins=60, range=(-1, 1), density=True, alpha=0.55, label=k)
            ax.set_title(f"FAGCN layer-1 alpha, {ds} (10%, seed 0)")
            ax.set_xlabel("alpha")
            ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fagcn_alpha_hist.png", dpi=150)
    if len(gamma):
        fig, axes = plt.subplots(1, gamma.dataset.nunique(), figsize=(5.5 * gamma.dataset.nunique(), 3.4))
        axes = np.atleast_1d(axes)
        for ax, (ds, g) in zip(axes, gamma.groupby("dataset")):
            for rate, gr in g.groupby("rate"):
                m = gr.groupby("k")["gamma"].mean()
                ax.plot(m.index, m.values, marker="o", label=f"{rate:.0%}")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(f"GPR-GNN gamma_k, {ds}")
            ax.set_xlabel("k (hops)")
            ax.legend(title="labels")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "gpr_gamma.png", dpi=150)
    print("\nsaved fagcn_alpha.csv, gpr_gamma.csv, dilution.csv and figures")


if __name__ == "__main__":
    main()
