#!/usr/bin/env python3
"""Extract ESM-2 (protein) and ESM-Pep (peptide) embeddings for the PepDAF subset."""

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, EsmModel

from pepdaf.data import RUNTIME_DIR, ROOT


def load_ids(data_dir):
    ids = []
    for name in ("train.tsv", "val.tsv", "test.tsv"):
        with (data_dir / name).open() as fh:
            ids.extend(r["id"] for r in csv.DictReader(fh, delimiter="\t"))
    return ids


@torch.no_grad()
def embed_batch(model, tok, seqs, device, max_len):
    too_long = [seq for seq in seqs if len(seq) > max_len - 2]
    if too_long:
        raise ValueError(
            f"Sequence length {len(too_long[0])} exceeds the {max_len - 2}-residue embedding limit"
        )
    enc = tok(seqs, return_tensors="pt", padding=True, truncation=False, max_length=max_len)
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model(**enc).last_hidden_state
    # strip CLS/EOS per sequence using attention mask
    embeds = []
    for i, seq in enumerate(seqs):
        # tokens: CLS + seq + EOS (+ pad)
        embeds.append(out[i, 1:1 + len(seq)].detach().cpu())
    return embeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data-dir", type=Path, default=RUNTIME_DIR)
    ap.add_argument("--esm2", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--esm-pep", type=Path, default=ROOT / "weights" / "esm-pep")
    args = ap.parse_args()

    pro_dir = args.data_dir / "esm_pro"
    pep_dir = args.data_dir / "esm_pep"
    pro_dir.mkdir(parents=True, exist_ok=True)
    pep_dir.mkdir(parents=True, exist_ok=True)

    esm2, esmpep = args.esm2, str(args.esm_pep)
    if not args.esm_pep.is_dir():
        ap.error("Supply the ESM-Pep checkpoint directory with --esm-pep")

    ids = load_ids(args.data_dir)
    structs = []
    for uid in ids:
        with (args.data_dir / "structures" / f"{uid}.json").open() as fh:
            structs.append(json.load(fh))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # proteins
    tok = AutoTokenizer.from_pretrained(esm2)
    model = EsmModel.from_pretrained(esm2).to(device).eval()
    for s in structs:
        out = pro_dir / f"{s['id']}.pt"
        if out.exists():
            continue
        emb = embed_batch(model, tok, [s["pro_seq"]], device, max_len=1024)[0]
        assert emb.shape[0] == len(s["pro_seq"]), (s["id"], emb.shape, len(s["pro_seq"]))
        torch.save(emb, out)
        print("pro", s["id"], emb.shape, flush=True)
    del model
    torch.cuda.empty_cache()

    # peptides (unique sequences)
    tok = AutoTokenizer.from_pretrained(esmpep)
    model = EsmModel.from_pretrained(esmpep).to(device).eval()
    seen = set()
    for s in structs:
        seq = s["pep_seq"]
        out = pep_dir / f"{seq}.pt"
        if seq in seen or out.exists():
            seen.add(seq)
            continue
        emb = embed_batch(model, tok, [seq], device, max_len=64)[0]
        assert emb.shape[0] == len(seq), (seq, emb.shape)
        torch.save(emb, out)
        seen.add(seq)
        print("pep", seq, emb.shape, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
