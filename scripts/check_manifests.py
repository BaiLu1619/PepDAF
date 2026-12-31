#!/usr/bin/env python3
"""Check the published split manifests without installing ML dependencies."""

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "data" / "splits"


def read(name):
    with (ROOT / f"{name}.tsv").open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    manifest = read("provenance")
    metadata = {row["id"]: row for row in manifest}
    seen_ids, seen_receptors, seen_peptides = set(), set(), set()
    for name, count in (("train", 489), ("val", 40), ("test", 40)):
        rows = read(name)
        assert len(rows) == count
        ids = {r["id"] for r in rows}
        receptors = {metadata[r["id"]]["receptor_sequence_sha256"] for r in rows}
        peptides = {r["pep_seq"] for r in rows}
        pairs = {(metadata[r["id"]]["receptor_sequence_sha256"], r["pep_seq"]) for r in rows}
        assert len(ids) == len(pairs) == count
        assert not (ids & seen_ids or receptors & seen_receptors or peptides & seen_peptides)
        for row in rows:
            assert (row["pdb"], row["pep_chain"]) == (
                metadata[row["id"]]["pdb"], metadata[row["id"]]["pep_chain"]
            )
        seen_ids.update(ids)
        seen_receptors.update(receptors)
        seen_peptides.update(peptides)
    assert len(seen_ids) == len(manifest) == len(metadata)
    print("Verified 489/40/40 samples, provenance, and exact sequence separation.")


if __name__ == "__main__":
    main()
