"""Data loading and training for the reference PepDAF architecture."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from pepdaf.amnet.net import AMNet
from pepdaf.amnet.pdb_graph import featurize_protein_graph
from pepdaf.amnet.pep_graph import featurize_peptide_graph
from pepdaf.net import ASMNet
from pepdaf.smnet.net import SMNet
from pepdaf.smnet.smiles_graph import featurize_smiles_graph


def sample_graphs(sample, data_dir, num_pos_emb=16, num_rbf=16, contact_cutoff=8.0, y=0.0):
    """Build the three PepDAF graphs for one prepared structure record."""
    data_dir = Path(data_dir)
    uid = sample["id"]
    protein_embed = data_dir / "esm_pro" / f"{uid}.pt"
    peptide_embed = data_dir / "esm_pep" / f"{sample['pep_seq']}.pt"
    missing = [str(path) for path in (protein_embed, peptide_embed) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{uid}: missing embeddings: {', '.join(missing)}")
    protein = {
        "name": uid,
        "seq": sample["pro_seq"],
        "coords": list(zip(sample["coords"]["N"], sample["coords"]["CA"],
                           sample["coords"]["C"], sample["coords"]["O"])),
        "embed": str(protein_embed),
        "epitope": sample["epitope"],
    }
    peptide = {
        "seq": sample["pep_seq"],
        "ids": np.asarray(sample["ids"], dtype=np.float32),
        "embed": str(peptide_embed),
    }
    smiles = {"seq": sample["smiles"], "name": sample["pep_seq"]}
    prot = featurize_protein_graph(
        protein, name=uid,
        num_pos_emb=num_pos_emb, num_rbf=num_rbf,
        contact_cutoff=contact_cutoff,
    )
    pep = featurize_peptide_graph(peptide, name=sample["pep_seq"])
    smi = featurize_smiles_graph(smiles)
    return {
        "peptide": pep,
        "protein": prot,
        "smiles": smi,
        "y": torch.tensor([float(y)], dtype=torch.float32),
    }


class AffinityDataset(torch.utils.data.Dataset):
    def __init__(self, split, num_pos_emb=16, num_rbf=16, contact_cutoff=8.0,
                 *, data_dir):
        data_dir = Path(data_dir)
        self.data_dir = data_dir
        with (data_dir / f"{split}.tsv").open() as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        self.ids = [r["id"] for r in rows]
        self.ys = [float(r["y"]) for r in rows]
        self.num_pos_emb = num_pos_emb
        self.num_rbf = num_rbf
        self.contact_cutoff = contact_cutoff

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        uid = self.ids[idx]
        with (self.data_dir / "structures" / f"{uid}.json").open() as fh:
            sample = json.load(fh)
        return sample_graphs(
            sample, self.data_dir,
            num_pos_emb=self.num_pos_emb, num_rbf=self.num_rbf,
            contact_cutoff=self.contact_cutoff, y=self.ys[idx],
        )


def build_model(device, improved=True, *, gcn_dims=(128, 128, 128)):
    gcn_dims = list(gcn_dims)
    amnet = AMNet(
        prot_emb_dim=1280, prot_gcn_dims=gcn_dims, prot_fc_dims=[1024, 128],
        pep_gcn_dims=gcn_dims, pep_fc_dims=[1024, 128],
        mlp_dims=[1024, 512], mlp_dropout=0.25, pocket_mean=improved,
    )
    smnet = SMNet(
        prot_emb_dim=1280, prot_gcn_dims=gcn_dims, prot_fc_dims=[1024, 128],
        drug_gcn_dims=gcn_dims, drug_fc_dims=[1024, 128],
        mlp_dims=[1024, 512], mlp_dropout=0.25, pocket_mean=improved,
    )
    return ASMNet(amnet, smnet, mlp_dims=[1024, 512], mlp_dropout=0.25,
                  branch_attention=improved).to(device)


def run_epoch(model, loader, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    losses, preds, trues = [], [], []
    for batch in loader:
        pep = batch["peptide"].to(device)
        pro = batch["protein"].to(device)
        smi = batch["smiles"].to(device)
        y = batch["y"].to(device).view(-1, 1)
        pred_three, pred_two = model(pro, pep, smi)
        loss = nn.functional.mse_loss(pred_three, y) + 0.5 * nn.functional.mse_loss(pred_two, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        losses.append(loss.item())
        preds.append(pred_three.detach().cpu().view(-1))
        trues.append(y.detach().cpu().view(-1))
    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    if len(pred) > 1:
        corr = float(np.corrcoef(pred, true)[0, 1])
    else:
        corr = float("nan")
    return float(np.mean(losses)), rmse, corr
