#!/usr/bin/env python3
"""Evaluate local PepDAF or the published PepAF ensemble on the fixed test set."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from pepdaf.data import RUNTIME_DIR, SPLITS, read_rows, validate_split_rows
from pepdaf.eval import (
    eval_predictions,
    load_local_checkpoint,
    load_published_checkpoint,
    metrics,
    published_checkpoints,
)
from pepdaf.training import AffinityDataset, build_model


def predict_published(checkpoints, loader, device):
    model = build_model(device, improved=False, gcn_dims=(128, 256, 256))
    preds = []
    for checkpoint in checkpoints:
        load_published_checkpoint(model, checkpoint)
        preds.append(eval_predictions(model, loader, device))
    return np.mean(preds, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    weights = ap.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path, help="A local PepDAF checkpoint")
    weights.add_argument("--published-dir", type=Path, help="PepAF directory with fold_1.pt to fold_5.pt")
    ap.add_argument("--data-dir", type=Path, default=RUNTIME_DIR)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--predictions", type=Path, help="Optional output TSV")
    args = ap.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    parts = {name: read_rows(args.data_dir / f"{name}.tsv") for name in SPLITS}
    validate_split_rows(args.data_dir, parts)
    data = AffinityDataset("test", data_dir=args.data_dir)
    if args.published_dir:
        try:
            checkpoints = published_checkpoints(args.published_dir)
        except FileNotFoundError as error:
            ap.error(str(error))
        pred = predict_published(checkpoints, DataLoader(list(data), batch_size=2), device)
    else:
        model = build_model(device)
        load_local_checkpoint(model, args.checkpoint, device)
        pred = eval_predictions(model, DataLoader(data, batch_size=2), device)
    print(json.dumps({"n": len(data), **metrics(np.asarray(data.ys), pred)}, indent=2))
    if args.predictions:
        with args.predictions.open("x", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(("id", "y", "prediction"))
            writer.writerows(zip(data.ids, data.ys, pred))


if __name__ == "__main__":
    main()
