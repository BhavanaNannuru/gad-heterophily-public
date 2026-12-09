# Architecture

How the pipeline is built and why each design choice was made.

## Overview

```
 GitHub (code) ──clone──► Colab T4 (compute) ◄──sync──► Hugging Face dataset repo (data, splits, results)

 raw .mat ─► loader ─► PyG graph (x, y, merged edge_index, per-relation edges, eligible mask)
                │
                ├─► split generator ─► saved splits (shared by all models)
                │
 config ───────►├─► model registry (MLP / GCN / GPR-GNN / FAGCN, one interface)
                │        │
                │        ▼
                └─► trainer (full-batch, early stop on val AUPRC) ─► evaluator
                                   │
                                   ▼
                 run outputs: metrics.json + scores for every node + model weights
                                   │
                                   ▼
            analysis (offline): main tables, homophily bins + bootstrap,
                                per-relation profile, alpha / gamma / dilution probes
```

The whole study is one grid, **dataset × model × label rate × seed** (2 × 4 × 4 × 5 = 160 evaluation runs, plus 512 tuning runs). Every run goes through the same data pipeline, splits, trainer and evaluator; only the model differs.

## Infrastructure

| Piece | Role | Why |
|---|---|---|
| GitHub (`gad-heterophily`) | code | versioned, reviewable; every run records the git commit it ran on |
| Google Colab, T4 GPU | compute | free GPU; the code tolerates disconnects |
| Hugging Face dataset repo (private) | raw data cache, splits, per-run results, analysis outputs | versioned storage outside Colab; can be made public later as the reproducibility artifact (minus raw data, which is not ours to redistribute) |

## Code layout

```
gad/
  config.py          protocol constants (datasets, rates, seeds, budgets, bins) in one place
  utils.py           seeding, config hashing, git commit, library versions
  data/
    loaders.py       .mat -> PyG Data; merged + per-relation graphs; Amazon eligibility mask
    splits.py        stratified splits, saved once and reused
  models/
    propagate.py     fast weighted sparse propagation (custom autograd over cuSPARSE CSR)
    base.py          shared model interface + common hyperparameter space
    mlp.py gcn.py gprgnn.py fagcn.py
  train/trainer.py   full-batch training, early stopping on validation AUPRC
  evaluation/metrics.py
  experiments/
    runner.py        phases: splits / smoke / tune / eval; resumable and shardable
    hub.py           Hugging Face sync (batched commits, download for resume)
  analysis/
    eda.py           dataset + homophily statistics
    results.py       main tables, label-rate curves, LaTeX
    structure.py     per-homophily-bin, degree and joint bins, paired bootstrap
    relations.py     per-relation bins, clustered-anomaly profile, FAGCN alpha by relation
    probes.py        FAGCN alpha by edge type, GPR-GNN gamma, embedding dilution
    homophily.py     homophily measures
tests/               pytest: layers vs PyG, gradient check, splits, metrics, homophily
notebooks/run_pipeline.ipynb   Colab launcher for every stage
docs/                this file, RESULTS.md, PROJECT_JOURNEY.md
```

## Data

- **Source:** CARE-GNN `Amazon.mat` / `YelpChi.mat` (DGL mirror as fallback), cached in the HF repo.
- **Graph:** all relations are loaded; models train on the merged `homo` graph, and per-relation graphs are kept for analysis. Edges are cleaned (no self-loops, undirected, no duplicates). Features are standardised per column.
- **Amazon eligibility:** nodes 0–3304 are excluded from all splits, following CARE-GNN (EDA confirmed they are all label 0 with no anomalies, i.e. unlabelled placeholders). They stay in the graph as message-passing neighbours.

## Splits

- Training labels: 1%, 5%, 10%, 20% of eligible nodes, stratified per class.
- **Validation = same size as training** (stratified); test = all remaining eligible nodes. A fixed large validation set would silently give the "1% label" setting far more labels through early stopping and threshold tuning.
- 5 evaluation seeds plus a separate **tuning seed (100)**, so hyperparameters are never chosen on a split that is later reported.
- Generated once, saved, uploaded to HF; every model loads the same files.

## Models

Shared contract: `forward(x, edge_index, return_aux=False)` returns **one logit per node** (anomaly score = sigmoid). With `return_aux=True` it also returns node embeddings, plus FAGCN's per-edge α per layer and GPR-GNN's γ. Each model prepares (and caches) its own normalised graph and declares its own hyperparameter search space.

| Model | Definition | Notes |
|---|---|---|
| MLP | 2–3 linear layers on features only | control: does the graph help at all? |
| GCN | L × [D^-1/2 (A+I) D^-1/2 H W], then linear head | verified equal to PyG `GCNConv` |
| GPR-GNN | H0 = ReLU(W1 x); Z = Σ_k γ_k Â^k H0 (K = 10); logit = W2 Z | γ learnable (PPR init), no weight decay on γ; propagates the hidden layer (equivalent to the original up to bias) so embeddings exist for probes |
| FAGCN | h0 = ReLU(W1 x); h ← Σ_j tanh(a(h_i) + b(h_j)) / √(d_i d_j) · h_j + ε h0 (L layers); logit = W2 h | no self-loops (ε residual replaces them); gate split into target + source terms to avoid an [E, 2·hidden] tensor; verified equal to PyG `FAConv` |

**Propagation.** All models use one custom sparse operation: out = A x with A[i, j] = w_ij. A `CSRGraph` precomputes the sparsity pattern of A and Aᵀ once; forward is a cuSPARSE CSR matmul, backward is Aᵀ g for the features and, only when weights are learnable (FAGCN), a chunked per-edge dot product for the weights. This is ~16–24× faster than scatter-based message passing on Amazon's very dense merged graph (736 neighbours per node on average) and avoids materialising edge × hidden tensors.

## Training

- Full-batch, Adam, `BCEWithLogitsLoss` with `pos_weight` = negatives / positives in the training set.
- Up to 300 epochs; early stopping on **validation AUPRC** with patience 50; best weights restored.
- All random sources seeded per run.

## Evaluation

- Threshold-free: AUPRC (average precision, primary), AUROC, Recall@K (K = number of true anomalies).
- Thresholded: threshold chosen on validation to maximise Macro-F1, then test Macro-F1, anomaly recall and precision.

## Experiments

1. **splits:** create and upload all splits.
2. **smoke:** one 50-epoch run per (dataset, model), reporting ms/epoch, peak GPU memory and a worst-case runtime estimate.
3. **tune:** 16 random configs per (dataset, label rate, model) from the model's grid, same budget for every model, selected by validation AUPRC on the tuning split.
4. **eval:** best config × 5 seeds.

Runs are identified by `{dataset}/{model}/rate{rr}_seed{s}_{config hash}`. Each saves `metrics.json` (config, metrics, curve, git commit, library versions), `scores.npz` (score for every node) and `model.pt`. Results sync to HF in batches (every 10 runs or 15 minutes). On startup the runner skips runs that already exist locally or on HF, so a Colab disconnect costs at most a few runs. `--shard i/n` splits the job list deterministically across workers.

## Analysis (offline, from saved scores and weights)

- **results.py:** mean ± std tables, gain over GCN, chosen hyperparameters, label-rate curves, LaTeX.
- **structure.py:** test anomalies binned by local homophily (merged graph and each relation), by degree tertile and jointly; per-bin recall (at the run's threshold) and AUPRC (bin anomalies vs all test normals); paired bootstrap of model − GCN per bin.
- **relations.py:** per-relation homophily and degree of camouflaged vs clustered anomalies; FAGCN α by relation and edge type, including saturation.
- **probes.py:** FAGCN α by edge type (anomaly/normal target ← source), GPR-GNN γ, embedding dilution (cosine between a node and its neighbourhood mean).

## Testing

`pytest tests`: from-scratch GCN and FAGCN layers match PyG's `GCNConv` / `FAConv` on a toy graph with copied weights; the custom propagation passes `torch.autograd.gradcheck`; splits are stratified, disjoint and deterministic; metrics match scikit-learn; homophily is correct on a hand-built graph; every model runs forward and backward.
