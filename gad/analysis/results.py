"""Main results: mean ± std over seeds, label-rate curves, LaTeX table.

python -m gad.analysis.results
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from gad import config as C

METRICS = ["test_auprc", "test_auroc", "test_rec_at_k", "test_macro_f1", "test_recall"]
FIG_DIR = C.RESULTS_DIR / "figures"
OUT_DIR = C.RESULTS_DIR / "analysis"


def load_runs(phase="eval") -> pd.DataFrame:
    rows = []
    for p in (C.RESULTS_DIR / "runs" / phase).glob("*/*/*/metrics.json"):
        m = json.loads(p.read_text())
        m.pop("curve", None)
        hp = m.pop("hparams")
        m["hparams"] = json.dumps(hp, sort_keys=True)
        m["run_dir"] = str(p.parent)
        rows.append(m)
    if not rows:
        raise RuntimeError(f"no {phase} runs found under {C.RESULTS_DIR / 'runs' / phase}")
    df = pd.DataFrame(rows)
    return df[df["status"] == "ok"].copy()


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["dataset", "rate", "model"])[METRICS]
    mean, std, n = g.mean(), g.std(), g.size().rename("n_seeds")
    return mean.join(std, rsuffix="_std").join(n)


def fmt(mean, std):
    return f"{mean:.3f}±{std:.3f}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_runs("eval")
    tab = summary_table(df)
    tab.to_csv(OUT_DIR / "main_results.csv")

    for metric in ["test_auprc", "test_auroc", "test_rec_at_k", "test_macro_f1"]:
        print(f"\n=== {metric} (mean±std over seeds) ===")
        wide = tab.apply(lambda r: fmt(r[metric], r[metric + "_std"]), axis=1).unstack("model")
        wide = wide[[m for m in C.MODELS if m in wide.columns]]
        print(wide.to_string())
        if metric == "test_auprc":
            wide.to_latex(OUT_DIR / "main_auprc.tex")

    # gain over GCN, per seed-mean
    print("\n=== AUPRC gain over GCN (mean over seeds) ===")
    m = tab["test_auprc"].unstack("model")
    print(m.sub(m["gcn"], axis=0).drop(columns="gcn").round(3).to_string())

    print("\n=== chosen hyperparameters ===")
    hp = df.groupby(["dataset", "rate", "model"])["hparams"].first()
    for k, v in hp.items():
        print(f"  {k[0]:8s} {k[1]:.2f} {k[2]:7s} {v}")

    # label-rate curves
    fig, axes = plt.subplots(1, len(C.DATASETS), figsize=(5 * len(C.DATASETS), 3.6))
    for ax, ds in zip(axes, C.DATASETS):
        if ds not in tab.index.get_level_values(0):
            continue
        t = tab.loc[ds]
        for model in C.MODELS:
            if model in t.index.get_level_values("model"):
                s = t.xs(model, level="model")
                ax.errorbar(s.index * 100, s["test_auprc"], yerr=s["test_auprc_std"], marker="o", capsize=3, label=model)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20], ["1%", "5%", "10%", "20%"])
        ax.set_xlabel("training labels")
        ax.set_ylabel("test AUPRC")
        ax.set_title(ds)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "auprc_vs_label_rate.png", dpi=150)
    print(f"\nsaved {OUT_DIR / 'main_results.csv'} and {FIG_DIR / 'auprc_vs_label_rate.png'}")


if __name__ == "__main__":
    main()
