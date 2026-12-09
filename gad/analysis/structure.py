"""Structural analysis: performance vs local label homophily of test anomalies.

For every eval run, test anomalies are binned by h(v) (share of same-label
neighbours). Per bin:
  recall_bin = share of the bin's anomalies flagged at the run's val-tuned threshold
  auprc_bin  = AUPRC of (bin's anomalies  vs  ALL test normal nodes)
             -> "how detectable is this kind of anomaly"
Controls: the same breakdown by degree tertile, and a joint homophily x degree grid.
Uncertainty: paired bootstrap of (model - GCN) per bin, resampling nodes within
each seed's test set, then averaging over seeds.

python -m gad.analysis.structure [--boot 200]
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gad import config as C
from gad.analysis.homophily import node_homophily
from gad.analysis.results import FIG_DIR, OUT_DIR, load_runs
from gad.data.loaders import load_dataset
from gad.data.splits import get_split
from gad.evaluation.metrics import fast_ap
from gad.models.propagate import degree

BIN_LABELS = ["[0,.2)", "[.2,.4)", "[.4,.6)", "[.6,.8)", "[.8,1]"]


def bin_of(values, edges):
    return np.clip(np.digitize(values, edges[1:-1]), 0, len(edges) - 2)


def load_scores(run_dir):
    return np.load(f"{run_dir}/scores.npz")["scores"]


def group_metrics(scores, thr, pos, neg):
    if len(pos) == 0:
        return np.nan, np.nan
    rec = float((scores[pos] >= thr).mean())
    idx = np.concatenate([pos, neg])
    lab = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return rec, fast_ap(lab, scores[idx])


def analyse_dataset(ds, runs, n_boot, rng):
    data = load_dataset(ds)
    y = data.y.numpy()
    n = data.num_nodes
    graphs = {"homo": data.edge_index, **data.rel_edge_index}
    h = {g: node_homophily(ei, data.y, n) for g, ei in graphs.items()}
    deg = degree(data.edge_index[1], n).numpy()
    elig_anom = np.where(data.eligible_mask.numpy() & (y == 1))[0]
    deg_cuts = np.quantile(deg[elig_anom], [1 / 3, 2 / 3])  # fixed per dataset
    deg_bin = np.digitize(deg, deg_cuts)  # 0 low, 1 mid, 2 high

    rows, boot_rows = [], []
    for rate, rdf in runs.groupby("rate"):
        per_seed = {}  # seed -> (pos_by_bin, neg, {model: (scores, thr)})
        for seed, sdf in rdf.groupby("seed"):
            test = get_split(data, ds, rate, int(seed))["test"].numpy()
            pos_all, neg = test[y[test] == 1], test[y[test] == 0]
            model_scores = {r.model: (load_scores(r.run_dir), r.threshold) for r in sdf.itertuples()}
            groups = {}
            for g in graphs:
                b = bin_of(h[g][pos_all], C.HOMOPHILY_BINS)
                for k in range(len(BIN_LABELS)):
                    groups[("homophily_" + g, BIN_LABELS[k])] = pos_all[(b == k) & ~np.isnan(h[g][pos_all])]
            for k, name in enumerate(["low", "mid", "high"]):
                groups[("degree", name)] = pos_all[deg_bin[pos_all] == k]
            hb = np.where(h["homo"][pos_all] < 0.5, "h<.5", "h>=.5")
            for k, name in enumerate(["low", "mid", "high"]):
                for hl in ["h<.5", "h>=.5"]:
                    groups[("joint", f"{hl}|deg_{name}")] = pos_all[(deg_bin[pos_all] == k) & (hb == hl)]
            for (kind, bin_name), pos in groups.items():
                for model, (s, thr) in model_scores.items():
                    rec, ap = group_metrics(s, thr, pos, neg)
                    rows.append(dict(dataset=ds, rate=rate, seed=seed, kind=kind, bin=bin_name,
                                     model=model, n_anom=len(pos), recall=rec, auprc=ap))
            per_seed[seed] = (groups, neg, model_scores)

        # paired bootstrap on the merged-graph homophily bins: model - GCN
        for bin_name in BIN_LABELS:
            for model in ["fagcn", "gprgnn", "mlp"]:
                d_ap, d_rec = [], []
                for _ in range(n_boot):
                    ap_diffs, rec_diffs = [], []
                    for seed, (groups, neg, ms) in per_seed.items():
                        pos = groups[("homophily_homo", bin_name)]
                        if len(pos) == 0 or model not in ms or "gcn" not in ms:
                            continue
                        rp = rng.choice(pos, len(pos))
                        rn = rng.choice(neg, len(neg))
                        lab = np.concatenate([np.ones(len(rp)), np.zeros(len(rn))])
                        idx = np.concatenate([rp, rn])
                        (sa, ta), (sg, tg) = ms[model], ms["gcn"]
                        ap_diffs.append(fast_ap(lab, sa[idx]) - fast_ap(lab, sg[idx]))
                        rec_diffs.append((sa[rp] >= ta).mean() - (sg[rp] >= tg).mean())
                    if ap_diffs:
                        d_ap.append(np.mean(ap_diffs))
                        d_rec.append(np.mean(rec_diffs))
                if d_ap:
                    boot_rows.append(dict(
                        dataset=ds, rate=rate, bin=bin_name, comparison=f"{model}-gcn",
                        d_auprc=np.mean(d_ap), auprc_lo=np.percentile(d_ap, 2.5), auprc_hi=np.percentile(d_ap, 97.5),
                        d_recall=np.mean(d_rec), recall_lo=np.percentile(d_rec, 2.5), recall_hi=np.percentile(d_rec, 97.5)))
    return pd.DataFrame(rows), pd.DataFrame(boot_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    runs = load_runs("eval")

    all_rows, all_boot = [], []
    for ds in C.DATASETS:
        r = runs[runs.dataset == ds]
        if len(r):
            a, b = analyse_dataset(ds, r, args.boot, rng)
            all_rows.append(a)
            all_boot.append(b)
    per_bin = pd.concat(all_rows)
    boot = pd.concat(all_boot)
    per_bin.to_csv(OUT_DIR / "per_bin.csv", index=False)
    boot.to_csv(OUT_DIR / "per_bin_bootstrap.csv", index=False)

    agg = per_bin.groupby(["dataset", "kind", "rate", "bin", "model"]).agg(
        n_anom=("n_anom", "mean"), auprc=("auprc", "mean"), recall=("recall", "mean"))
    pd.set_option("display.width", 200)
    for kind in ["homophily_homo", "degree", "joint"]:
        for metric in ["auprc", "recall"]:
            print(f"\n=== {metric} by {kind} bin (mean over seeds) ===")
            t = agg.xs(kind, level="kind")[metric].unstack("model")
            t = t[[m for m in C.MODELS if m in t.columns]]
            t.insert(0, "n_anom", agg.xs(kind, level="kind")["n_anom"].groupby(level=[0, 1, 2]).first().round(0))
            print(t.round(3).to_string())

    print("\n=== bootstrap: model - GCN per homophily bin, 95% CI ([lo, hi] excluding 0 = significant) ===")
    for r in boot.itertuples():
        sig = "*" if (r.auprc_lo > 0 or r.auprc_hi < 0) else " "
        print(f"{r.dataset:8s} {r.rate:.2f} {r.bin:8s} {r.comparison:11s} "
              f"dAUPRC={r.d_auprc:+.3f} [{r.auprc_lo:+.3f},{r.auprc_hi:+.3f}]{sig}  "
              f"dRecall={r.d_recall:+.3f} [{r.recall_lo:+.3f},{r.recall_hi:+.3f}]")

    # figure: per-bin AUPRC at 10% labels
    hb = agg.xs("homophily_homo", level="kind")
    fig, axes = plt.subplots(1, len(C.DATASETS), figsize=(5.5 * len(C.DATASETS), 3.6))
    for ax, ds in zip(axes, C.DATASETS):
        try:
            t = hb.loc[(ds, 0.10)]["auprc"].unstack("model").reindex(BIN_LABELS)
        except KeyError:
            continue
        t = t[[m for m in C.MODELS if m in t.columns]]
        t.plot.bar(ax=ax, rot=0)
        ax.set_title(f"{ds}, 10% labels")
        ax.set_xlabel("local homophily of test anomaly")
        ax.set_ylabel("AUPRC (bin anomalies vs all normals)")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "auprc_by_homophily_bin.png", dpi=150)
    print(f"\nsaved per_bin.csv, per_bin_bootstrap.csv, figures/auprc_by_homophily_bin.png")


if __name__ == "__main__":
    main()
