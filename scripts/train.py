#!/usr/bin/env python3
"""Train PepDAF on a fixed sequence-grouped split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from pepdaf.data import RUNTIME_DIR, read_rows, validate_split_rows
from pepdaf.eval import eval_predictions, metrics
from pepdaf.training import AffinityDataset, build_model, run_epoch

SEEDS = (43, 44, 45)


def train_for_seed(seed, args, cached, y, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = DataLoader(cached["train"], batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(cached["val"], batch_size=2, num_workers=0)
    test_loader = DataLoader(cached["test"], batch_size=2, num_workers=0)
    model = build_model(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    best_rmse, best_epoch, stale = float("inf"), 0, 0
    checkpoint = args.out / f"seed_{seed}.pt"
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, loader, device, opt)
        val = eval_predictions(model, val_loader, device)
        score = metrics(y["val"], val)["rmse"]
        print(f"seed={seed} epoch={epoch:02d} train_rmse={tr[1]:.4f} val_rmse={score:.4f}", flush=True)
        if score < best_rmse:
            best_rmse, best_epoch, stale = score, epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_epoch == 0:
        raise RuntimeError(f"No finite validation RMSE for seed {seed}")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return {"seed": seed, "best_epoch": best_epoch, "stopped_epoch": epoch}, {
        "val": eval_predictions(model, val_loader, device),
        "test": eval_predictions(model, test_loader, device),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path,
                    default=RUNTIME_DIR)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--baselines-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    parts = {s: read_rows(args.data_dir / f"{s}.tsv") for s in ("train", "val", "test")}
    validate_split_rows(args.data_dir, parts)
    y = {s: np.array([float(r["y"]) for r in values]) for s, values in parts.items()}
    print("samples:", {key: len(value) for key, value in parts.items()}, flush=True)
    summary = dict(counts={s: len(r) for s, r in parts.items()}, seeds=[],
                   epoch_cap=args.epochs, patience=args.patience, models=[])
    with (args.out / "predictions.tsv").open("w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(("model", "seed", "split", "id", "y", "prediction"))

        def store(name, parameters, predictions):
            item = dict(model=name, **parameters)
            for s, pred in predictions.items():
                item[s] = metrics(y[s], pred)
                writer.writerows((name, parameters.get("seed", ""), s, r["id"], v, p)
                                 for r, v, p in zip(parts[s], y[s], pred))
            fh.flush()
            summary["models"].append(item)
            (args.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(item), flush=True)

        train_mean = y["train"].mean()
        store("mean", {}, {s: np.full(y[s].shape, train_mean) for s in ("val", "test")})
        if not args.baselines_only:
            cached = {s: list(AffinityDataset(s, data_dir=args.data_dir)) for s in parts}
            for seed in SEEDS:
                parameters, pred = train_for_seed(seed, args, cached, y, device)
                summary["seeds"].append(seed)
                store("pepdaf", parameters, pred)


if __name__ == "__main__":
    main()
