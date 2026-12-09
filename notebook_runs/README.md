# Notebook runs

Executed copies of `notebooks/run_pipeline.ipynb`, saved from Colab **with outputs**, as a record of the actual runs behind `docs/RESULTS.md`.

| File | Session | What it ran |
|---|---|---|
| `2026_11_19_session1_amazon.ipynb` | Colab session 1 | setup, tests (after the tanh-saturation test fix), EDA, splits, smoke test (after the cuSPARSE speedup), Amazon tuning (256 runs) and Amazon evaluation (80 runs) |
| `2026_11_19_session2_yelpchi_analysis.ipynb` | Colab session 2 | setup, YelpChi tuning (256 runs) and evaluation (80 runs), then all analysis on both datasets: results tables, homophily bins + bootstrap, probes, per-relation analysis, figures, uploads to HF, and an `eda.json` re-run for archiving |

Both notebooks were checked for credential strings before archiving (none found). Session 1's "fetch results" and analysis cells were never run there; all analysis outputs are in session 2. The tests/EDA/splits/smoke outputs exist only in session 1.

Notes:
- These are archives: re-run `notebooks/run_pipeline.ipynb`, not these copies.
- Tokens are read from Colab Secrets and never printed, so the saved outputs contain no credentials. Check before committing anyway.
