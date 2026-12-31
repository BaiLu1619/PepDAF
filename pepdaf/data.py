"""Paths and integrity checks for the fixed PepDAF splits."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "splits"
RUNTIME_DIR = ROOT / "data" / "runtime"
SPLITS = ("train", "val", "test")


def read_rows(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def validate_split_rows(data_dir, splits):
    """Reject missing structures, label mismatches, and exact overlap."""
    prior = {"pro_seq": set(), "pep_seq": set()}
    seen_ids = set()
    for name, rows in splits.items():
        if not rows:
            raise ValueError(f"{name}: empty split")
        sequences = {key: set() for key in prior}
        pairs = set()
        for row in rows:
            uid = row["id"]
            path = data_dir / "structures" / f"{uid}.json"
            with path.open() as fh:
                sample = json.load(fh)
            pair = (sample["pro_seq"], sample["pep_seq"])
            if uid in seen_ids or pair in pairs:
                raise ValueError(f"{name}: duplicate sample or sequence pair: {uid}")
            if (sample["pep_seq"] != row["pep_seq"]
                    or len(sample["pro_seq"]) != int(row["pro_len"])
                    or float(sample["y"]) != float(row["y"])):
                raise ValueError(f"{name}: TSV and structure record disagree: {uid}")
            seen_ids.add(uid)
            pairs.add(pair)
            for field in prior:
                sequences[field].add(sample[field])
        for field in prior:
            if prior[field] & sequences[field]:
                raise ValueError(f"{name}: {field} overlaps an earlier split")
            prior[field].update(sequences[field])
