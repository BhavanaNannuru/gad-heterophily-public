"""Dataset statistics + homophily per relation.  python -m gad.analysis.eda"""
import json

import numpy as np

from gad import config as C
from gad.analysis.homophily import class_homophily, edge_homophily
from gad.data.loaders import AMAZON_UNLABELED, RELATIONS, load_dataset, load_mat, raw_adj_stats


def describe(ds: str) -> dict:
    mat = load_mat(ds)
    data = load_dataset(ds)
    y, n = data.y, data.num_nodes
    elig = data.eligible_mask
    out = {
        "nodes": n, "features": int(data.x.size(1)),
        "anomalies": int(y.sum()), "anomaly_ratio": round(float(y.float().mean()), 4),
        "eligible_nodes": int(elig.sum()),
        "eligible_anomaly_ratio": round(float(y[elig].float().mean()), 4),
    }
    if ds == "amazon":
        out["anomalies_in_first_3305"] = int(y[:AMAZON_UNLABELED].sum())
        out["labels_in_first_3305"] = sorted(int(v) for v in np.unique(y[:AMAZON_UNLABELED].numpy()))
    rels = {}
    for r in ["homo"] + RELATIONS[ds]:
        ei = data.edge_index if r == "homo" else data.rel_edge_index[r]
        ch = class_homophily(ei, y, n, mask=elig)
        rels[r] = {
            **raw_adj_stats(mat[r]),
            "undirected_edges": int(ei.size(1) // 2),
            "mean_degree": round(ei.size(1) / n, 2),
            "edge_homophily": round(edge_homophily(ei, y), 4),
            "anomaly_homophily": round(ch.get(1, float("nan")), 4),
            "normal_homophily": round(ch.get(0, float("nan")), 4),
        }
    out["relations"] = rels
    return out


def main():
    report = {ds: describe(ds) for ds in C.DATASETS}
    for ds, r in report.items():
        print(f"\n=== {ds} ===")
        for k, v in r.items():
            if k != "relations":
                print(f"  {k}: {v}")
        print(f"  {'relation':9s} {'und.edges':>10s} {'mean_deg':>8s} {'symm':>5s} {'loops':>6s} "
              f"{'edge_h':>7s} {'anom_h':>7s} {'norm_h':>7s}")
        for rel, s in r["relations"].items():
            print(f"  {rel:9s} {s['undirected_edges']:>10d} {s['mean_degree']:>8.2f} {str(s['symmetric']):>5s} "
                  f"{s['self_loops']:>6d} {s['edge_homophily']:>7.3f} {s['anomaly_homophily']:>7.3f} "
                  f"{s['normal_homophily']:>7.3f}")
    out = C.RESULTS_DIR / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "eda.json").write_text(json.dumps(report, indent=1))
    print(f"\nsaved {out / 'eda.json'}")


if __name__ == "__main__":
    main()
