"""Project-wide constants and paths.

Everything that defines the experimental protocol lives here, so the protocol
is stated in exactly one place.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("GAD_ROOT", Path(__file__).resolve().parents[1]))
RAW_DIR = ROOT / "raw_data"
SPLIT_DIR = ROOT / "splits"
RESULTS_DIR = ROOT / "results"

# Hugging Face dataset repo for splits/results, e.g. "BhavanaNannuru/gad-heterophily-results".
# None -> everything stays local.
HF_REPO = os.environ.get("HF_REPO") or None

DATASETS = ["amazon", "yelpchi"]
MODELS = ["mlp", "gcn", "gprgnn", "fagcn"]
LABEL_RATES = [0.01, 0.05, 0.10, 0.20]
EVAL_SEEDS = [0, 1, 2, 3, 4]
TUNE_SEED = 100  # separate split + init seed used only for hyperparameter selection

N_TUNE_CONFIGS = 16
MAX_EPOCHS = 300
PATIENCE = 50

# Local-homophily bins for the structural analysis (right-open, last bin includes 1.0)
HOMOPHILY_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
