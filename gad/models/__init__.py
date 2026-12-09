from gad.models.fagcn import FAGCN
from gad.models.gcn import GCN
from gad.models.gprgnn import GPRGNN
from gad.models.mlp import MLP

MODELS = {"mlp": MLP, "gcn": GCN, "gprgnn": GPRGNN, "fagcn": FAGCN}

# keys in a run config that are training settings, not model constructor args
TRAIN_KEYS = {"lr", "weight_decay"}


def build_model(name: str, in_dim: int, hparams: dict):
    kwargs = {k: v for k, v in hparams.items() if k not in TRAIN_KEYS}
    return MODELS[name](in_dim, **kwargs)
