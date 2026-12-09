# Results

Heterophily-aware GNNs (FAGCN, GPR-GNN) vs. a standard GCN and a feature-only MLP for semi-supervised node anomaly detection on Amazon and YelpChi.

Protocol (details in [ARCHITECTURE.md](ARCHITECTURE.md)): merged ("homo") graph, stratified splits with validation set the same size as the training set, 16 random hyperparameter configs per (dataset, label rate, model) tuned on a separate split (seed 100), then the best config evaluated on 5 seeds. All numbers are test-set means ± std over the 5 seeds. AUPRC is the primary metric; its random baseline equals the anomaly ratio (0.095 on Amazon's eligible nodes, 0.145 on YelpChi).

Raw outputs live in the Hugging Face results repo (`results/analysis/*.csv`, `results/figures/*.png`).

---

## 0. The datasets confirm the camouflage premise

Class-wise homophily = average share of a node's neighbours that share its label.

| Dataset / relation | undirected edges | anomaly homophily | normal homophily |
|---|---|---|---|
| Amazon merged | 4,398,392 | **0.103** | 0.969 |
| Amazon U-P-U (same product) | 175,608 | 0.100 | 0.951 |
| Amazon U-S-U (same star rating within a week) | 3,566,479 | 0.103 | 0.972 |
| Amazon U-V-U (similar review text) | 1,036,737 | 0.182 | 0.971 |
| YelpChi merged | 3,846,979 | **0.195** | 0.868 |
| YelpChi R-U-R (same user) | 49,315 | 0.925 | 0.996 |
| YelpChi R-T-R (same product, same month) | 573,616 | 0.180 | 0.860 |
| YelpChi R-S-R (same product, same rating) | 3,402,743 | 0.205 | 0.865 |

Anomalies are strongly heterophilic on every high-volume relation; normal nodes are strongly homophilic. Only YelpChi's R-U-R is homophilic for fraud, and it is tiny (1.3% of merged edges). The YelpChi values match those reported by the CARE-GNN authors (e.g. 0.184 merged, 0.909 R-U-R), which validates the data loader. Amazon users 0–3304 all carry label 0 with no anomalies, confirming the CARE-GNN convention of excluding them.

---

## 1. Main result: GCN collapses; which model wins depends on the dataset

**Test AUPRC** (best per row in bold):

| | MLP | GCN | GPR-GNN | FAGCN |
|---|---|---|---|---|
| Amazon 1% | 0.715 ± 0.063 | 0.410 ± 0.043 | **0.739 ± 0.072** | 0.555 ± 0.087 |
| Amazon 5% | 0.824 ± 0.056 | 0.501 ± 0.039 | **0.840 ± 0.063** | 0.793 ± 0.041 |
| Amazon 10% | 0.871 ± 0.005 | 0.546 ± 0.042 | **0.885 ± 0.007** | 0.854 ± 0.007 |
| Amazon 20% | 0.886 ± 0.004 | 0.586 ± 0.050 | **0.897 ± 0.008** | 0.874 ± 0.004 |
| YelpChi 1% | 0.343 ± 0.027 | 0.184 ± 0.016 | 0.289 ± 0.061 | **0.365 ± 0.037** |
| YelpChi 5% | 0.444 ± 0.011 | 0.235 ± 0.008 | 0.442 ± 0.007 | **0.494 ± 0.035** |
| YelpChi 10% | 0.481 ± 0.006 | 0.251 ± 0.004 | 0.486 ± 0.012 | **0.547 ± 0.011** |
| YelpChi 20% | 0.552 ± 0.006 | 0.266 ± 0.005 | 0.526 ± 0.007 | **0.581 ± 0.016** |

Other metrics (AUROC, Recall@K, Macro-F1) give the same ranking; full tables in `main_results.csv`. AUROC is saturated on Amazon (0.90–0.97 for every model except GCN), which is why AUPRC is the primary metric.

**Findings**

1. **GCN is the worst model everywhere**, by a wide margin: about 0.3 AUPRC below the feature-only MLP on both datasets at every label rate. Neighbourhood averaging does not just fail to help; it destroys signal the node's own features carry.
2. **Heterophily-aware models recover most of GCN's loss**, but whether they add value beyond ignoring the graph depends on the dataset:
   - **YelpChi:** FAGCN is the best model at every label rate, beating the MLP by +0.02 (1%) to +0.07 (10%) AUPRC. GPR-GNN roughly ties the MLP.
   - **Amazon:** the MLP is already near the top. GPR-GNN beats it by only +0.01–0.02; FAGCN is below it at every rate. The tuned configs say why: GPR-GNN chose α = 0.9 (keep ~90% of the node's own signal) at 5–20%, and GCN chose a single layer at every rate. On Amazon, **the best models are the ones that propagate least.**
3. **More labels help every model**, roughly monotonically. FAGCN's lead over the MLP on YelpChi grows from 1% to 10% labels, then shrinks slightly at 20%.
4. **Amazon at 1% labels is noisy** (8 training and 8 validation anomalies): FAGCN's 0.555 ± 0.087 reflects unreliable model selection as much as model quality.

---

## 2. Structural analysis: a significant crossover by local homophily

Test anomalies are binned by local homophily h(v) on the merged graph (share of same-label neighbours). Per bin, AUPRC is computed for that bin's anomalies against **all** test normal nodes.

**YelpChi, 10% labels:**

| h(v) of anomaly | n anomalies | MLP | GCN | GPR-GNN | FAGCN |
|---|---|---|---|---|---|
| [0, .2): camouflaged | 3679 | 0.416 | 0.104 | 0.398 | **0.454** |
| [.2, .4) | 1279 | 0.223 | 0.137 | 0.245 | **0.303** |
| [.4, .6) | 137 | 0.034 | **0.116** | 0.051 | 0.058 |
| [.6, .8): clustered | 196 | 0.035 | **0.526** | 0.059 | 0.135 |
| [.8, 1] | 48 | 0.005 | **0.403** | 0.031 | 0.057 |

- **On camouflaged anomalies (h < .4, ~95% of YelpChi anomalies), FAGCN is best and GCN is worst.**
- **On clustered anomalies (h ≥ .6), GCN is best by far and the MLP is nearly blind.** Averaging over mostly-fraudulent neighbours amplifies the signal.
- FAGCN is the best compromise across bins but recovers only a fraction of GCN's advantage on clustered anomalies (0.135 vs 0.526).
- The pattern holds at every label rate. A paired bootstrap of (model − GCN) per bin (200 resamples of nodes within each seed's test set, averaged over seeds) gives 95% intervals excluding zero in both directions: e.g. at 10%, FAGCN − GCN = +0.350 [+0.343, +0.357] in [0, .2) and −0.391 [−0.425, −0.359] in [.6, .8).

**Amazon cannot show a crossover:** ~90% of its test anomalies have h < .2 and none have h ≥ .6. Within the bins that exist, the ranking matches the main table (GPR-GNN ≳ MLP > FAGCN ≫ GCN).

**Degree control.** Bins by degree tertile (and a joint homophily × degree grid) do not explain the effect away. On YelpChi, FAGCN's advantage concentrates in **low-degree** anomalies (AUPRC 0.35–0.44 vs MLP 0.22–0.32 at 5–20% labels). On Amazon, high-degree anomalies are hardest for every model.

---

## 3. Where clustered fraudsters come from: R-S-R spam campaigns, not R-U-R

Per-relation profile of YelpChi anomalies:

| YelpChi anomalies | n | R-U-R homophily (avg degree) | R-T-R homophily (degree) | R-S-R homophily (degree) |
|---|---|---|---|---|
| Camouflaged (merged h < .2) | 4594 | 0.961 (0.3) | 0.139 (26) | 0.128 (153) |
| Clustered (merged h ≥ .6) | 304 | 0.375 (0.1) | 0.550 (23) | **0.749** (191) |

- **Clustered fraudsters get their fraudulent neighbours through R-S-R** ("same product, same star rating"): homophily 0.75 over ~191 neighbours. This is consistent with coordinated campaigns of fake reviews hitting the same product with the same rating.
- **R-U-R is not the driver.** Although highly homophilic, it is 1.3% of the merged graph's edges and an anomaly has on average 0.1–0.3 R-U-R neighbours; R-S-R makes up 88.5% of merged edges and dominates.
- Amazon has **no** clustered anomalies on any relation (0 with merged h ≥ .6; per-relation homophily of camouflaged anomalies ≤ 0.17), which explains why the graph adds little there.

---

## 4. Mechanism probes

### 4.1 GCN embeddings fully dilute into the neighbourhood

Cosine similarity between a node's final embedding and the mean of its neighbours' embeddings:

| | anomalies | normals |
|---|---|---|
| GCN, YelpChi (all rates) | **0.991 – 0.998** | 0.995 – 0.999 |
| GCN, Amazon | 0.656 – 0.676 | 0.882 – 0.909 |
| FAGCN, YelpChi | 0.532 – 0.735 | 0.731 – 0.791 |
| FAGCN, Amazon | 0.297 – 0.381 | 0.806 – 0.860 |
| Input features (reference) | 0.234 (Y) / 0.272 (A) | 0.242 (Y) / 0.209 (A) |

On YelpChi, GCN's representation of every node is essentially its neighbourhood average, so fraudsters are indistinguishable from their surroundings. This is the proposal's motivating claim, measured directly. FAGCN keeps anomalies far less similar to their neighbourhood than normal nodes. Caveat: the MLP also shows such a gap (any good classifier separates anomalies from their mostly-normal neighbours), so the striking number is GCN's near-1.0.

### 4.2 GPR-GNN learns a near-identity filter on Amazon and a partly high-pass one on YelpChi

- **Amazon (5–20%):** γ₀ ≈ 1.25–1.28 and γ_k ≤ 0.23 for k ≥ 1. The filter is essentially "use the node itself", i.e. an MLP.
- **YelpChi (10–20%):** large positive γ₀–γ₂ (short-range smoothing) and **negative γ_k at long range** (k ≥ 6 at 10%, k ≥ 5 at 20%; down to −0.17): a partly high-pass long-range component.

### 4.3 FAGCN's gate saturates and is neither label-aware nor relation-aware

FAGCN computes a per-edge coefficient α_ij = tanh(a(h_i) + b(h_j)); the theory predicts α < 0 (subtract) on anomaly←normal edges.

- **Saturation:** most α values sit at ±1. On Amazon (10%, layer 1) nearly every edge has α ≈ +1, so FAGCN reduces to plain normalised summation plus its ε residual. Across settings 28–64% (YelpChi) and 56–93% (Amazon) of gate values have |α| > 0.99.
- **Not label-aware:** on YelpChi, mean α on anomaly←normal edges ≈ normal←normal edges (e.g. 0.559 vs 0.580 at 10%, layer 1); the histograms overlap almost perfectly.
- **Not relation-aware:** R-S-R and R-T-R edges receive identical α (0.559 vs 0.553), although the relations behave very differently. On R-U-R, anomaly←normal α is *higher* than normal←normal (0.633 vs 0.453): the opposite of the theory.
- **Likely reason:** the gate is a sum of a target term and a source term, so every target node ranks its neighbours in the same order. It cannot express "keep neighbours that are similar to me". This mirrors the "static attention" limitation identified for GAT (Brody et al., GATv2). FAGCN's gains on YelpChi therefore appear to come from retaining the node's own representation (the ε residual; the tuned ε is 0.5 in most YelpChi settings) rather than from adaptive frequency selection.

---

## 5. Answers to the proposal's questions

| Question | Answer |
|---|---|
| When do heterophily-aware GNNs outperform a standard GCN? | Always, by a large margin, on both benchmarks, because GCN's averaging collapses on camouflaged fraud. Against the stronger MLP baseline, only FAGCN on YelpChi gives a clear gain. |
| How does the advantage depend on label availability? | The advantage over GCN holds at every label rate. FAGCN's lead over the MLP on YelpChi grows from 1% to 10% labels. At 1% everything is noisier, especially on Amazon. |
| Does the gain concentrate on anomalies surrounded by normal nodes? | Yes. FAGCN and the MLP win on low-homophily anomalies, while GCN wins on the ~5% of YelpChi anomalies in high-homophily (R-S-R spam-campaign) neighbourhoods. The crossover is significant in both directions. |

## 6. Limitations

- **Two datasets only.** Amazon contains no clustered anomalies, so the crossover is shown on YelpChi alone.
- **Standard GNNs only.** No graph-anomaly-specific baselines (e.g. BWGNN, GHRN) were run; the proposal did not include them.
- **Bootstrap intervals are optimistic.** They resample nodes within each seed but do not capture seed-to-seed variation. The large effects (GCN collapse, crossover) far exceed any reasonable uncertainty; small differences (e.g. GPR-GNN vs MLP on Amazon) should not be called significant.
- **Fixed tuning budget** (16 random configs from a fixed grid). Low-label settings select models with very few validation anomalies (8 on Amazon at 1%).
- **Merged graph for training.** Per-relation or relation-aware models (e.g. separate R-S-R channels) were not trained; the per-relation results suggest they matter.
- **Proxy labels.** YelpChi labels come from Yelp's filter and Amazon labels from helpful-vote thresholds, not confirmed fraud.
