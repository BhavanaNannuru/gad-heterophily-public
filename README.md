# gad-heterophily

Evaluating heterophily-aware GNNs (FAGCN, GPR-GNN) against GCN and a feature-only MLP for semi-supervised graph anomaly detection on the Amazon and YelpChi fraud benchmarks (CS 512 project, UIUC).

Research questions:
- When do heterophily-aware GNNs outperform a standard GCN for node anomaly detection?
- How does their advantage change with label availability (1%, 5%, 10%, 20%)?
- Does the gain concentrate on anomalies with low local label homophily (fraudsters surrounded by normal nodes)?

## Documentation

| Document | Contents |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | All results in words and tables, answers to the research questions, limitations |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Pipeline design: data, splits, models, training, evaluation, experiments, analysis |
| [docs/PROJECT_JOURNEY.md](docs/PROJECT_JOURNEY.md) | What was tried, in what order, and why, including problems and corrected hypotheses |
| [notebook_runs/](notebook_runs/) | Executed Colab notebooks with all outputs: the actual runs behind the results |

## Key findings

Test AUPRC, mean over 5 seeds, at 10% training labels (full tables in RESULTS.md):

| | MLP | GCN | GPR-GNN | FAGCN |
|---|---|---|---|---|
| Amazon | 0.871 | 0.546 | **0.885** | 0.854 |
| YelpChi | 0.481 | 0.251 | 0.486 | **0.547** |

1. **GCN's neighbourhood averaging collapses detection.** It is ~0.3 AUPRC below a feature-only MLP on both datasets at every label rate, and on YelpChi its embeddings become indistinguishable from their neighbourhood (cosine 0.99).
2. **Heterophily-aware models recover most of that loss.** FAGCN is best on YelpChi at every label rate; on Amazon nothing meaningfully beats the MLP, and the best models are the ones that propagate least.
3. **Significant crossover by local homophily.** FAGCN and the MLP win on camouflaged anomalies (~95% of YelpChi fraud); GCN wins on the ~5% of YelpChi anomalies that cluster through R-S-R ("same product, same rating") spam campaigns. Amazon has no clustered anomalies.
4. **FAGCN's gate saturates and is neither label- nor relation-aware.** Its advantage comes from retaining each node's own representation, not from adaptive frequency selection.

## Layout

```
gad/
  config.py     protocol constants (datasets, rates, seeds, budgets)
  data/         .mat -> PyG graphs; stratified splits
  models/       MLP, GCN, GPR-GNN, FAGCN on a shared fast sparse propagation
  train/        full-batch trainer, early stopping on val AUPRC
  evaluation/   AUPRC, AUROC, Recall@K, Macro-F1, anomaly recall/precision
  experiments/  splits / smoke / tune / eval runner, Hugging Face sync
  analysis/     EDA, results tables, homophily bins + bootstrap, per-relation analysis, probes
tests/          pytest (layers vs PyG, gradient check, splits, metrics, homophily)
notebooks/      run_pipeline.ipynb: Colab launcher for every stage (clean, no outputs)
notebook_runs/  executed copies of the launcher, with outputs, for reference
docs/           results, architecture, project journey
```

## Infrastructure

- Code: this repo
- Compute: Google Colab (T4) clones and runs the repo
- Raw data cache, splits, run results, analysis outputs: private Hugging Face dataset repo (`results/runs/{tune,eval}/...` per run, `results/analysis/*.csv`, `results/figures/*.png`)

## Running

Open `notebooks/run_pipeline.ipynb` in Colab (T4), add `HF_TOKEN` (write access) and `GH_TOKEN` (read access to this repo) to Colab Secrets, and run the cells in order. Stages:

```
python -m pytest -q tests                              # layer checks vs PyG, splits, metrics
python -m gad.analysis.eda                             # dataset + homophily statistics
python -m gad.experiments.runner --phase splits        # stratified splits (saved, reused)
python -m gad.experiments.runner --phase smoke         # timing / memory check
python -m gad.experiments.runner --phase tune          # 16 configs per (dataset, rate, model)
python -m gad.experiments.runner --phase eval          # best config x 5 seeds
python -m gad.analysis.results                         # main table + label-rate curves
python -m gad.analysis.structure                       # per-homophily-bin analysis + bootstrap
python -m gad.analysis.probes                          # FAGCN alpha, GPR gamma, embedding dilution
python -m gad.analysis.relations                       # per-relation analysis, FAGCN alpha by relation
```

Set `HF_REPO` (env var) to sync splits and results with a Hugging Face dataset repo; runs are resumable and shardable (`--shard i/n`). Use `--datasets amazon` / `--datasets yelpchi` to split long phases across sessions.

## Protocol

- Datasets: Amazon (users) and YelpChi (reviews) from CARE-GNN; merged `homo` graph for training, per-relation graphs kept for analysis. Amazon nodes 0-3304 are excluded from splits (CARE-GNN convention).
- Splits: train = 1/5/10/20% of eligible nodes (stratified), val = same size as train, test = rest. 5 evaluation seeds + a separate tuning seed (100).
- Training: full-batch Adam, BCE with pos_weight = neg/pos, early stopping on validation AUPRC (patience 50, max 300 epochs).
- Tuning: 16 random configs per (dataset, label rate, model), equal budget for every model.
- Metrics: AUPRC (primary), AUROC, Recall@K, and Macro-F1 / anomaly recall / precision at a validation-tuned threshold.

## Data and citation

The graph versions of the datasets come from the CARE-GNN release (Dou et al., CIKM 2020). Underlying data: YelpChi from Rayana & Akoglu (KDD 2015) and Mukherjee et al. (2013); Amazon from McAuley & Leskovec (WWW 2013). The raw `.mat` files are not redistributed here.
