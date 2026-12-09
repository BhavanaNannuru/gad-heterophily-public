"""Full-batch training with early stopping on validation AUPRC."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from gad.config import MAX_EPOCHS, PATIENCE
from gad.evaluation.metrics import evaluate
from gad.models import build_model
from gad.utils import set_seed


@torch.no_grad()
def predict(model, x, edge_index, return_aux=False):
    model.eval()
    out = model(x, edge_index, return_aux=return_aux)
    if return_aux:
        logit, aux = out
        return torch.sigmoid(logit).cpu().numpy(), aux
    return torch.sigmoid(out).cpu().numpy()


def train_run(model_name, data, split, hparams, seed, device,
              max_epochs=MAX_EPOCHS, patience=PATIENCE, log_every=10):
    """Train one model on one split. Returns (result dict, scores [N], state_dict)."""
    set_seed(seed)
    x = data.x.to(device)
    y = data.y.to(device)
    ei = data.edge_index.to(device)
    tr, va = split["train"].to(device), split["val"].to(device)
    y_np = data.y.numpy()
    va_np = split["val"].numpy()

    model = build_model(model_name, x.size(1), hparams).to(device)
    opt = torch.optim.Adam(model.param_groups(hparams["weight_decay"]), lr=hparams["lr"])
    n_pos = y[tr].sum().item()
    pos_weight = torch.tensor((len(tr) - n_pos) / max(n_pos, 1), device=device)

    best_auprc, best_epoch, best_state, bad = -1.0, 0, None, 0
    curve = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        logit = model(x, ei)
        loss = F.binary_cross_entropy_with_logits(logit[tr], y[tr].float(), pos_weight=pos_weight)
        loss.backward()
        opt.step()

        s = predict(model, x, ei)
        val_auprc = float(average_precision_score(y_np[va_np], s[va_np]))
        if val_auprc > best_auprc:
            best_auprc, best_epoch, bad = val_auprc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if epoch % log_every == 0 or epoch == 1:
            curve.append({"epoch": epoch, "loss": float(loss.item()), "val_auprc": val_auprc})
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    scores = predict(model, x, ei)
    result = evaluate(scores, y_np, split)
    result.update({
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "train_seconds": round(time.time() - t0, 2),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None,
        "curve": curve,
    })
    return result, scores.astype(np.float32), {k: v.cpu() for k, v in best_state.items()}
