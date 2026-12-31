#!/usr/bin/env python3
"""Predict pK for prepared PepDAF JSON records."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from pepdaf.data import RUNTIME_DIR
from pepdaf.eval import (
    eval_predictions,
    load_local_checkpoint,
    load_published_checkpoint,
    published_checkpoints,
)
from pepdaf.training import build_model, sample_graphs


REQUIRED_FIELDS = ("id", "pro_seq", "pep_seq", "coords", "epitope", "ids", "smiles")


class GraphDataset(torch.utils.data.Dataset):
    def __init__(self, records, embed_dir):
        self.records = records
        self.embed_dir = embed_dir

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        sample = self.records[idx]
        return sample_graphs(sample, self.embed_dir, y=sample.get("y", 0.0))


def read_record(path):
    with path.open() as fh:
        sample = json.load(fh)
    missing = [field for field in REQUIRED_FIELDS if field not in sample]
    if missing:
        raise ValueError(f"{path}: missing fields: {', '.join(missing)}")
    if len(sample["epitope"]) != len(sample["pro_seq"]):
        raise ValueError(f"{path}: epitope length does not match receptor sequence")
    if len(sample["ids"]) != len(sample["pep_seq"]):
        raise ValueError(f"{path}: IUPred features do not match peptide length")
    return sample


def collect_records(paths, directory):
    files = list(paths)
    if directory is not None:
        files.extend(sorted(directory.glob("*.json")))
    if not files:
        raise ValueError("Supply --json and/or --json-dir")
    records, seen = [], set()
    for path in files:
        sample = read_record(path)
        if sample["id"] in seen:
            raise ValueError(f"Duplicate sample id: {sample['id']}")
        seen.add(sample["id"])
        records.append(sample)
    return records


def predict_local(checkpoint, loader, device):
    model = build_model(device)
    load_local_checkpoint(model, checkpoint, device)
    return eval_predictions(model, loader, device)


def predict_published(directory, loader, device):
    model = build_model(device, improved=False, gcn_dims=(128, 256, 256))
    preds = []
    for checkpoint in published_checkpoints(directory):
        load_published_checkpoint(model, checkpoint)
        preds.append(eval_predictions(model, loader, device))
    return np.mean(preds, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    weights = ap.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path, help="A local PepDAF checkpoint")
    weights.add_argument("--published-dir", type=Path, help="PepAF directory with fold_1.pt to fold_5.pt")
    ap.add_argument("--json", type=Path, nargs="+", default=[], help="Prepared structure JSON files")
    ap.add_argument("--json-dir", type=Path, help="Directory of prepared structure JSON files")
    ap.add_argument("--embed-dir", type=Path, default=RUNTIME_DIR,
                    help="Directory containing esm_pro/ and esm_pep/")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--predictions", type=Path, help="Optional output TSV")
    args = ap.parse_args()
    try:
        records = collect_records(args.json, args.json_dir)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        ap.error(str(error))
    torch.set_num_threads(2)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = GraphDataset(records, args.embed_dir)
    loader = DataLoader(data, batch_size=2)
    if args.published_dir:
        try:
            pred = predict_published(args.published_dir, loader, device)
        except FileNotFoundError as error:
            ap.error(str(error))
    else:
        pred = predict_local(args.checkpoint, loader, device)
    rows = []
    for sample, value in zip(records, pred):
        row = {"id": sample["id"], "prediction": float(value)}
        if "y" in sample:
            row["y"] = float(sample["y"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.predictions:
        fieldnames = ["id", "prediction"] + (["y"] if any("y" in row for row in rows) else [])
        with args.predictions.open("x", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
