#!/usr/bin/env python3
"""Reconstruct graph inputs for the published split manifests."""

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from pepdaf.data import RUNTIME_DIR, SPLITS, SPLITS_DIR, read_rows, validate_split_rows
from pepdaf.preprocess import parse_complex
from pepdaf.smnet.pep_to_smiles import pep_to_smiles


def get_pdb(pdb, expected_hash, pdb_dir, offline):
    """Use a snapshot PDB, or download that entry from RCSB."""
    path = pdb_dir / f"{pdb}.pdb"
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        with urlopen(f"https://files.rcsb.org/download/{pdb.upper()}.pdb", timeout=60) as fh:
            raw = fh.read()
        if b"\nATOM  " not in raw:
            raise ValueError(f"RCSB returned no coordinates for {pdb}")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        print(f"{pdb}: PDB snapshot differs; checking parsed sequences and interface", flush=True)
    return path


def load_iupred(directory):
    path = directory / "iupred2a_lib.py"
    if not path.is_file() or not (directory / "data").is_dir():
        raise ValueError("--iupred-dir must contain iupred2a_lib.py and data/")
    spec = importlib.util.spec_from_file_location("iupred2a_lib", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_sample(row, meta, path, iupred, target):
    uid = row["id"]
    protein_chain = meta["receptor_chain"]
    sample = parse_complex(str(path), row["pep_chain"], 8.0,
                           receptor_chains={protein_chain} if protein_chain else None,
                           require_contact=bool(protein_chain))
    if (sample is None
            or sample["pep_seq"] != row["pep_seq"]
            or hashlib.sha256(sample["pro_seq"].encode()).hexdigest() != meta["receptor_sequence_sha256"]
            or len(sample["pro_seq"]) != int(row["pro_len"])
            or sum(sample["epitope"]) != int(row["n_epitope"])):
        raise ValueError(f"{uid}: PDB sequence or interface differs from the reference manifest")

    peptide = sample["pep_seq"]
    ids = np.column_stack([
        np.asarray(iupred.iupred(peptide, "long")[0], dtype=np.float32),
        np.asarray(iupred.iupred(peptide, "short")[0], dtype=np.float32),
        np.asarray(iupred.anchor2(peptide), dtype=np.float32),
    ])
    smiles = pep_to_smiles(peptide)
    if ids.shape != (len(peptide), 3) or smiles is None:
        raise ValueError(f"{uid}: peptide preprocessing failed")
    sample.update(id=uid, pdb=row["pdb"], pep_chain=row["pep_chain"],
                  y=float(row["y"]), ids=ids.tolist(), smiles=smiles)
    target.write_text(json.dumps(sample) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-dir", type=Path, default=SPLITS_DIR)
    ap.add_argument("--data-dir", type=Path, default=RUNTIME_DIR)
    ap.add_argument("--pdb-dir", type=Path, default=RUNTIME_DIR / "pdb")
    ap.add_argument("--iupred-dir", type=Path, required=True)
    ap.add_argument("--offline", action="store_true", help="Use only PDB files already present")
    args = ap.parse_args()
    iupred = load_iupred(args.iupred_dir)
    splits = {name: read_rows(args.manifest_dir / f"{name}.tsv") for name in SPLITS}
    manifest = {row["id"]: row for row in read_rows(args.manifest_dir / "provenance.tsv")}
    pending, pdbs = [], {}
    target_dir = args.data_dir / "structures"
    target_dir.mkdir(parents=True, exist_ok=True)
    for group in splits.values():
        for row in group:
            uid, pdb = row["id"], row["pdb"]
            if not re.fullmatch(r"[a-z0-9_]+", uid, re.I) or not re.fullmatch(r"[a-z0-9]{4}", pdb):
                raise ValueError(f"Invalid sample or PDB ID: {uid}, {pdb}")
            meta = manifest[uid]
            if (pdb, row["pep_chain"]) != (meta["pdb"], meta["pep_chain"]):
                raise ValueError(f"{uid}: manifest chain mismatch")
            target = target_dir / f"{uid}.json"
            if not target.is_file():
                if pdbs.setdefault(pdb, meta["pdb_sha256"]) != meta["pdb_sha256"]:
                    raise ValueError(f"{pdb}: conflicting snapshot checksums")
                pending.append((row, meta, target))
    args.pdb_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = dict(zip(pdbs, pool.map(
            lambda pdb: get_pdb(pdb, pdbs[pdb], args.pdb_dir, args.offline), pdbs
        )))
    for row, meta, target in pending:
        prepare_sample(row, meta, paths[row["pdb"]], iupred, target)

    validate_split_rows(args.data_dir, splits)
    for name in SPLITS:
        source = args.manifest_dir / f"{name}.tsv"
        target = args.data_dir / source.name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
    print(f"Prepared {len(pending)} structures. Samples: "
          + ", ".join(f"{name}={len(rows)}" for name, rows in splits.items()))


if __name__ == "__main__":
    main()
