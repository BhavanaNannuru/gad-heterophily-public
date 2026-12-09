"""Experiment runner.

  python -m gad.experiments.runner --phase splits   # create + upload all splits
  python -m gad.experiments.runner --phase smoke    # 1 short run per (dataset, model), timings
  python -m gad.experiments.runner --phase tune     # N_TUNE_CONFIGS configs per (dataset, rate, model)
  python -m gad.experiments.runner --phase eval     # best config x EVAL_SEEDS

Resumable: finished runs (local or on the HF repo) are skipped.
Shardable: --shard i/n runs only jobs with hash(job) % n == i.
"""
import argparse
import hashlib
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from gad import config as C
from gad.data.loaders import load_dataset
from gad.data.splits import get_split, split_summary
from gad.experiments.hub import HubSync
from gad.models import MODELS
from gad.train.trainer import train_run
from gad.utils import config_hash, get_device, git_commit, lib_versions, rate_tag

SMOKE_DEFAULTS = {
    "mlp": {"num_layers": 2},
    "gcn": {"num_layers": 2},
    "gprgnn": {"K": 10, "alpha": 0.1, "dprate": 0.5},
    "fagcn": {"num_layers": 2, "eps": 0.3},
}
SMOKE_COMMON = {"lr": 0.01, "weight_decay": 5e-5, "dropout": 0.2, "hidden_dim": 64}


def sample_configs(model: str, n: int, seed: int = 0) -> list[dict]:
    space = MODELS[model].search_space()
    keys = sorted(space)
    grid = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]
    if len(grid) <= n:
        return grid
    pick = np.random.default_rng(seed).choice(len(grid), size=n, replace=False)
    return [grid[i] for i in sorted(pick)]


def run_dir(phase, ds, model, rate, seed, hparams) -> Path:
    return C.RESULTS_DIR / "runs" / phase / ds / model / f"{rate_tag(rate)}_seed{seed}_{config_hash(hparams)}"


def best_config(ds, model, rate) -> dict:
    d = C.RESULTS_DIR / "runs" / "tune" / ds / model
    best = None
    for p in sorted(d.glob(f"{rate_tag(rate)}_seed{C.TUNE_SEED}_*/metrics.json")):
        m = json.loads(p.read_text())
        if m.get("status") == "ok" and (best is None or m["val_auprc"] > best["val_auprc"]):
            best = m
    if best is None:
        raise RuntimeError(f"no tuning results for {ds}/{model}/{rate_tag(rate)} - run --phase tune first")
    return best["hparams"]


def in_shard(job_key: str, shard: tuple[int, int]) -> bool:
    i, n = shard
    return int(hashlib.sha1(job_key.encode()).hexdigest(), 16) % n == i


def build_jobs(phase, datasets, models, rates, n_configs):
    jobs = []
    for ds in datasets:
        if phase == "smoke":
            for m in models:
                jobs.append((ds, m, 0.10, C.TUNE_SEED, {**SMOKE_COMMON, **SMOKE_DEFAULTS[m]}))
            continue
        for rate in rates:
            for m in models:
                if phase == "tune":
                    jobs += [(ds, m, rate, C.TUNE_SEED, cfg) for cfg in sample_configs(m, n_configs)]
                elif phase == "eval":
                    cfg = best_config(ds, m, rate)
                    jobs += [(ds, m, rate, s, cfg) for s in C.EVAL_SEEDS]
    return jobs


def run_jobs(phase, jobs, hub, shard, max_epochs, device):
    jobs = [j for j in jobs if in_shard(f"{phase}|{j[0]}|{j[1]}|{j[2]}|{j[3]}|{config_hash(j[4])}", shard)]
    # smoke runs are a timing check: always rerun them
    todo = jobs if phase == "smoke" else [j for j in jobs if not (run_dir(phase, *j) / "metrics.json").exists()]
    print(f"[{phase}] {len(jobs)} jobs in shard, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    meta = {"git_commit": git_commit(), "versions": lib_versions()}
    data_cache = {}
    t_start = time.time()
    for i, (ds, model, rate, seed, hp) in enumerate(todo, 1):
        if ds not in data_cache:
            data_cache.clear()
            data_cache[ds] = load_dataset(ds)
        data = data_cache[ds]
        split = get_split(data, ds, rate, seed)
        out_dir = run_dir(phase, ds, model, rate, seed, hp)
        out_dir.mkdir(parents=True, exist_ok=True)
        record = {"phase": phase, "dataset": ds, "model": model, "rate": rate, "seed": seed,
                  "hparams": hp, "config_hash": config_hash(hp), **meta,
                  "timestamp": datetime.now(timezone.utc).isoformat()}
        try:
            eps = 50 if phase == "smoke" else max_epochs
            result, scores, state = train_run(model, data, split, hp, seed, device, max_epochs=eps)
            record.update(status="ok", **result)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            record.update(status="oom", val_auprc=-1.0)
            scores = state = None
        files = []
        if scores is not None and phase == "eval":
            np.savez_compressed(out_dir / "scores.npz", scores=scores)
            torch.save(state, out_dir / "model.pt")
            files += [out_dir / "scores.npz", out_dir / "model.pt"]
        (out_dir / "metrics.json").write_text(json.dumps(record, indent=1))
        files.append(out_dir / "metrics.json")
        if phase != "smoke":
            hub.add_run(*files)

        el = time.time() - t_start
        if record["status"] == "ok":
            msg = (f"val_auprc={record['val_auprc']:.4f} test_auprc={record['test_auprc']:.4f} "
                   f"({record['train_seconds']}s, best ep {record['best_epoch']}/{record['epochs_run']}, "
                   f"{record['peak_gpu_mb']} MB)")
        else:
            msg = "OUT OF MEMORY"
        eta = el / i * (len(todo) - i) / 60
        print(f"[{i}/{len(todo)}] {ds} {model} {rate_tag(rate)} seed{seed} {config_hash(hp)}: {msg} | eta {eta:.0f} min",
              flush=True)
    hub.flush(f"{phase} results")


def smoke_report(datasets, models, n_configs):
    """Extrapolate total runtime from the smoke runs (50 epochs each)."""
    print("\n=== smoke-test timing (50 epochs) ===")
    total = 0.0
    for ds in datasets:
        for m in models:
            p = next((C.RESULTS_DIR / "runs" / "smoke" / ds / m).glob("*/metrics.json"), None)
            if p is None:
                continue
            r = json.loads(p.read_text())
            if r["status"] != "ok":
                print(f"{ds:8s} {m:7s} OOM")
                continue
            per_epoch = r["train_seconds"] / r["epochs_run"]
            # pessimistic: every run goes to MAX_EPOCHS
            n_runs = len(C.LABEL_RATES) * (n_configs + len(C.EVAL_SEEDS))
            est = per_epoch * C.MAX_EPOCHS * n_runs
            total += est
            print(f"{ds:8s} {m:7s} {per_epoch * 1000:7.1f} ms/epoch  peak {r['peak_gpu_mb']} MB  "
                  f"test_auprc@50ep={r['test_auprc']:.3f}  worst-case grid time {est / 60:.0f} min")
    print(f"worst-case total for tune+eval: {total / 3600:.1f} h (early stopping makes it shorter)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["splits", "smoke", "tune", "eval"])
    ap.add_argument("--datasets", nargs="+", default=C.DATASETS)
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--rates", nargs="+", type=float, default=C.LABEL_RATES)
    ap.add_argument("--n-configs", type=int, default=C.N_TUNE_CONFIGS)
    ap.add_argument("--max-epochs", type=int, default=C.MAX_EPOCHS)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no-hub", action="store_true")
    args = ap.parse_args()

    hub = HubSync(None if args.no_hub else C.HF_REPO)
    print(f"device={get_device()}  hub={'on: ' + hub.repo_id if hub.enabled else 'off'}")

    if args.phase == "splits":
        hub.download(["splits/**"])
        for ds in args.datasets:
            data = load_dataset(ds)
            for rate in args.rates:
                for seed in C.EVAL_SEEDS + [C.TUNE_SEED]:
                    s = split_summary(get_split(data, ds, rate, seed), data.y)
                    if seed == C.EVAL_SEEDS[0]:
                        print(f"{ds:8s} {rate_tag(rate)}: " + "  ".join(
                            f"{k}={v['n']} ({v['n_anom']} anom)" for k, v in s.items()))
        hub.upload_folder(C.SPLIT_DIR, "splits")
        return

    hub.download(["splits/**"])
    if args.phase in ("tune", "eval"):
        # files live under results/ in the HF repo (paths mirror the local layout)
        hub.download([f"results/runs/{args.phase}/**/metrics.json"]
                     + (["results/runs/tune/**/metrics.json"] if args.phase == "eval" else []))
    shard = tuple(int(v) for v in args.shard.split("/"))
    jobs = build_jobs(args.phase, args.datasets, args.models, args.rates, args.n_configs)
    run_jobs(args.phase, jobs, hub, shard, args.max_epochs, get_device())
    if args.phase == "smoke":
        smoke_report(args.datasets, args.models, args.n_configs)


if __name__ == "__main__":
    main()
