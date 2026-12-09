# Project journey: what was tried, and why

A chronological record of the decisions, problems and turns in this project, including the ones that did not work. Results themselves are in [RESULTS.md](RESULTS.md); the system design is in [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Starting point: the proposal

The CS 512 proposal asks whether heterophily-aware GNNs (GPR-GNN, FAGCN) beat a standard GCN for semi-supervised graph anomaly detection on Amazon and YelpChi, how this depends on label availability (1–20%), and whether any gain concentrates on anomalies surrounded by normal nodes.

**Motivating idea.** GCN averages each node with its neighbours, a low-pass filter. Fraudsters camouflage by connecting mostly to normal nodes, so averaging pulls their representation toward "normal". GPR-GNN (a learnable global polynomial filter, coefficients may be negative) and FAGCN (a learnable per-edge coefficient in (−1, 1), so a node can subtract a neighbour) can keep the high-frequency "I differ from my neighbours" signal.

**Scope decision.** The whole pipeline (data, all four models, every analysis) was built end to end rather than one model per person, with the aim of a result solid enough to extend into a paper.

## 2. Architecture decisions, and why

| Decision | Alternatives considered | Why this one |
|---|---|---|
| PyTorch Geometric, models written from scratch | DGL (ships the datasets) | Custom layers are easier to write and modify, and a paper needs modified layers; loading the .mat files ourselves is ~20 lines |
| GitHub + Colab T4 + Hugging Face | Colab only, local only, Drive for results | Clean versioned code, free GPU, and a versioned results store that can later become the public reproducibility artifact |
| Load every relation, train on the merged graph | merged only; per-relation only | Keeps the baseline simple while leaving per-relation analysis open (it ended up explaining the main result) |
| Validation set = training set size | fixed 10% validation | Otherwise the "1% labels" setting silently uses ~11% of labels through early stopping and threshold tuning |
| Separate tuning seed (100) | tune on an evaluation seed | Avoids reporting results on the split the hyperparameters were chosen on |
| Tune per (dataset, label rate, model), 16 random configs each | tune once and reuse | The best regularisation at 1% labels differs from 20%; an equal budget keeps the comparison fair |
| Save the score of every node for every run | save only metrics | All structural analysis runs offline on saved scores without retraining |
| One logit per node + `BCEWithLogitsLoss(pos_weight)` | 2-class softmax | Equivalent for binary detection, simpler; class weighting handles the imbalance |
| AUPRC as the primary metric | AUROC | AUROC flatters rare-class detection (it is saturated on Amazon); AUPRC's random baseline equals the anomaly ratio |
| Resumable, shardable runner with batched HF uploads | one long notebook loop | Colab sessions time out; a disconnect should cost at most a few runs |

## 3. Implementation and first validation

All models share one interface and expose their internals (embeddings, FAGCN α, GPR-GNN γ) for later probes. A pytest suite checks the from-scratch GCN and FAGCN layers against PyG's `GCNConv` and `FAConv` with copied weights.

**First test run: 13 of 14 passed.** The failure was a wrong test: it required |α| < 1 strictly, but tanh rounds to exactly ±1.0 in float32. Relaxed to ≤ 1. This was an early hint that FAGCN's gate saturates, which later became a finding.

## 4. Data check (EDA)

- The per-relation anomaly homophily on YelpChi (0.195 merged, 0.925 R-U-R, 0.180 R-T-R, 0.205 R-S-R) matched the CARE-GNN authors' published values, which validated the loader.
- Amazon nodes 0–3304 were all label 0 with zero anomalies, confirming the convention of excluding them.
- The camouflage premise held strongly: anomaly homophily 0.10 (Amazon) and 0.20 (YelpChi), against 0.97 and 0.87 for normal nodes.

## 5. Performance problem: a 67-hour estimate

The first smoke test (one 50-epoch run per dataset × model) extrapolated the full grid to **~67 hours** worst case. The bottleneck was the propagation step: a chunked scatter (`index_add_`) that struggled on Amazon's extremely dense merged graph (mean degree 736).

**Fix:** a `CSRGraph` that precomputes the sparsity pattern of A and Aᵀ once, with propagation as a cuSPARSE CSR matrix multiply inside a custom autograd function. Result: 16–24× faster (e.g. Amazon GCN 829 → 52 ms/epoch, GPR-GNN 4154 → 173 ms/epoch), with **identical** validation and test AUPRC on every smoke run, confirming the rewrite was exact. The worst-case grid estimate fell to 7.6 hours.

## 6. Running the grid

Tuning and evaluation ran per dataset in two Colab sessions (Amazon and YelpChi in parallel); this works without conflicts because each dataset writes to its own folders. Early stopping kept most runs well short of 300 epochs.

**Two operational fixes along the way:**
- Hugging Face progress bars flooded the notebook output (~5,000 lines per phase). Disabled in `hub.py`.
- **Download-path bug:** results are stored under `results/runs/...` in the HF repo, but the resume and analysis downloads looked for `runs/...`. The first analysis attempt therefore saw only the session's own 80 YelpChi runs instead of all 160. Fixed the patterns; nothing was lost, since all runs had uploaded correctly.

## 7. Interpreting the results: hypotheses and corrections

1. **Main table.** GCN collapsed everywhere, far below the feature-only MLP. FAGCN won on YelpChi; on Amazon the MLP was already near the top and the best models were the ones that propagate least (GPR-GNN tuned to α = 0.9; GCN to one layer).
2. **First hypothesis: R-U-R.** YelpChi's "same user" relation is the only one that is homophilic for fraud (0.925). The guess was that FAGCN wins on YelpChi by keeping R-U-R neighbours and suppressing the rest.
3. **Structural analysis** revealed a significant **crossover**: FAGCN and the MLP win on camouflaged anomalies, while GCN wins strongly on the ~5% of YelpChi anomalies in high-homophily neighbourhoods. Amazon has no such anomalies, which explains the dataset difference.
4. **FAGCN α probe: the theory was not supported.** α was nearly identical on anomaly←normal and normal←normal edges and mostly saturated at ±1. Interpretation: FAGCN's gate is a sum of a target term and a source term, so every node ranks its neighbours in the same order and cannot express "keep neighbours similar to me" (analogous to GAT's static-attention limitation).
5. **Per-relation analysis (added to test the R-U-R hypothesis): the hypothesis was wrong.** Clustered fraudsters get their fraud neighbours through **R-S-R** (same product, same rating; homophily 0.75 over ~191 neighbours), consistent with coordinated spam campaigns. R-U-R is too sparse to matter (1.3% of merged edges, 0.1–0.3 R-U-R neighbours per anomaly). FAGCN's α was also identical across relations, so the gate is not relation-aware either.

The corrected picture is the one in RESULTS.md: most fraud is camouflaged on every relation, a small share forms product-level spam clusters, and averaging helps only for the latter.

## 8. What was deliberately not done (yet)

- **Ablations** (FAGCN with α ≥ 0, per-relation training, depth sensitivity): optional in the proposal; the results suggest per-relation or relation-aware training would be the most informative.
- **Graph-anomaly-specific baselines** (BWGNN, GHRN) and **more datasets**: needed for a paper, outside the proposal's scope.
- **Possible paper directions** suggested by the findings, pending a literature check:
  - a dynamic, non-saturating FAGCN gate that can compare a node with its neighbour (e.g. GATv2-style or similarity-based);
  - node-adaptive mixing of averaging and self-features, motivated by the crossover;
  - an analysis paper on when the graph helps in fraud detection.
