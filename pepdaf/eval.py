"""Checkpoint loading, batched prediction, and affinity metrics."""

import numpy as np
import torch


# Released PepAF checkpoints retain layers that the published forward path does not use.
PUBLISHED_RETIRED_PREFIXES = (
    "linear1.", "linear2.", "linear3.", "linear4.", "linear5.",
    "amnet.top_fc_", "smnet.top_fc_",
)


def metrics(y, p):
    err = p - y
    r = None if np.std(y) == 0 or np.std(p) < 1e-12 else float(np.corrcoef(y, p)[0, 1])
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))),
                pearson=r, prediction_mean=float(np.mean(p)), prediction_sd=float(np.std(p)))


def eval_predictions(model, loader, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            args = [batch[name].to(device) for name in ("protein", "peptide", "smiles")]
            preds.append(model(*args)[0].flatten().cpu().numpy())
    return np.concatenate(preds).astype(np.float64)


def load_local_checkpoint(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def load_published_checkpoint(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith(PUBLISHED_RETIRED_PREFIXES)})
    return model


def published_checkpoints(directory):
    paths = [directory / f"fold_{i}.pt" for i in range(1, 6)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing published checkpoints: " + ", ".join(missing))
    return paths
