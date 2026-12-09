"""Per-relation analysis (no training).

1. Detection by per-relation local homophily (reads per_bin.csv from structure.py).
2. Where do "clustered" anomalies (merged-graph homophily >= 0.6) get their
   anomalous neighbours from? Mean per-relation homophily / degree of those nodes
   vs camouflaged anomalies (homophily < 0.2).
3. FAGCN alpha on merged-graph edges, split by which relation(s) the edge comes from.

python -m gad.analysis.relations
"""
import json

import numpy as np
import pandas as pd
import torch

from gad import config as C
from gad.analysis.homophily import node_homophily
from gad.analysis.results import OUT_DIR, load_runs
from gad.data.loaders import RELATIONS, load_dataset
from gad.models import build_model
from gad.models.propagate import degree
from gad.utils import get_device

EDGE_TYPES = {"A<-N": (1, 0), "N<-N": (0, 0), "A<-A": (1, 1), "N<-A": (0, 1)}


def relation_bins():
    p = OUT_DIR / "per_bin.csv"
    if not p.exists():
        print("per_bin.csv not found - run gad.analysis.structure first")
        return
    df = pd.read_csv(p)
    df = df[df.kind.str.startswith("homophily_net_")]
    agg = df.groupby(["dataset", "kind", "rate", "bin", "model"]).agg(
        n_anom=("n_anom", "mean"), auprc=("auprc", "mean"))
    for (ds, kind), g in agg.groupby(level=[0, 1]):
        t = g.droplevel([0, 1])["auprc"].unstack("model")
        t = t[[m for m in C.MODELS if m in t.columns]]
        t.insert(0, "n_anom", g.droplevel([0, 1])["n_anom"].groupby(level=[0, 1]).first().round(0))
        print(f"\n=== {ds}: AUPRC by local homophily on relation {kind.replace('homophily_', '')} ===")
        print(t.round(3).to_string())


def clustered_anomaly_profile(data, ds):
    y, n = data.y, data.num_nodes
    elig = data.eligible_mask.numpy()
    anom = elig & (y.numpy() == 1)
    h_homo = node_homophily(data.edge_index, y, n)
    groups = {"camouflaged (h<.2)": anom & (h_homo < 0.2),
              "clustered (h>=.6)": anom & (h_homo >= 0.6)}
    rows = []
    for gname, m in groups.items():
        row = {"dataset": ds, "group": gname, "n": int(m.sum())}
        for r in RELATIONS[ds]:
            ei = data.rel_edge_index[r]
            h_r = node_homophily(ei, y, n)
            d_r = degree(ei[1], n).numpy()
            row[f"{r}_h"] = float(np.nanmean(h_r[m])) if m.any() else np.nan
            row[f"{r}_deg"] = float(d_r[m].mean()) if m.any() else np.nan
        rows.append(row)
    return rows


def edge_relation_masks(data):
    """For each relation, a bool mask over merged-graph edges saying whether the edge is in it."""
    n = data.num_nodes
    src, dst = data.edge_index.numpy()
    keys = src.astype(np.int64) * n + dst
    out = {}
    for r, ei in data.rel_edge_index.items():
        rk = ei[0].numpy().astype(np.int64) * n + ei[1].numpy()
        out[r] = np.isin(keys, rk)
    return out


@torch.no_grad()
def alpha_by_relation(runs, device):
    rows = []
    for ds in C.DATASETS:
        dr = runs[(runs.dataset == ds) & (runs.model == "fagcn")]
        if not len(dr):
            continue
        data = load_dataset(ds)
        x, ei = data.x.to(device), data.edge_index.to(device)
        y = data.y.numpy()
        elig = data.eligible_mask.numpy()
        src, dst = data.edge_index.numpy()
        both = elig[src] & elig[dst]
        rel = edge_relation_masks(data)
        print(f"{ds}: share of merged edges in each relation: "
              + ", ".join(f"{r}={m.mean():.3f}" for r, m in rel.items()))
        for r in dr.itertuples():
            model = build_model("fagcn", data.x.size(1), json.loads(r.hparams)).to(device)
            model.load_state_dict(torch.load(f"{r.run_dir}/model.pt", map_location=device))
            model.eval()
            _, aux = model(x, ei, return_aux=True)
            for layer, a in enumerate(aux["alpha"]):
                a = a.numpy()
                for rname, rm in rel.items():
                    for et, (yt, ys) in EDGE_TYPES.items():
                        m = both & rm & (y[dst] == yt) & (y[src] == ys)
                        if m.sum() >= 20:
                            rows.append(dict(dataset=ds, rate=r.rate, seed=r.seed, layer=layer + 1,
                                             relation=rname, edge_type=et, mean_alpha=a[m].mean(),
                                             frac_negative=(a[m] < 0).mean(),
                                             frac_saturated=(np.abs(a[m]) > 0.99).mean()))
            del model, aux
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    device = get_device()

    relation_bins()

    prof = []
    for ds in C.DATASETS:
        prof += clustered_anomaly_profile(load_dataset(ds), ds)
    prof = pd.DataFrame(prof)
    prof.to_csv(OUT_DIR / "anomaly_relation_profile.csv", index=False)
    print("\n=== camouflaged vs clustered anomalies: per-relation homophily (_h) and degree (_deg) ===")
    for ds, g in prof.groupby("dataset"):
        print(g.dropna(axis=1, how="all").round(3).to_string(index=False))

    print()
    al = alpha_by_relation(load_runs("eval"), device)
    al.to_csv(OUT_DIR / "fagcn_alpha_by_relation.csv", index=False)
    if len(al):
        print("\n=== FAGCN alpha on merged edges, by source relation (layer 1, mean over seeds) ===")
        t = al[al.layer == 1].groupby(["dataset", "rate", "relation", "edge_type"])[
            ["mean_alpha", "frac_negative", "frac_saturated"]].mean()
        print(t.unstack("edge_type").round(3).to_string())
    print("\nsaved anomaly_relation_profile.csv, fagcn_alpha_by_relation.csv")


if __name__ == "__main__":
    main()
