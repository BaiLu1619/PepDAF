"""Convert PDB chains to receptor coordinates, sequences, and a pocket mask."""

import numpy as np
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser, is_aa


def residue_backbone(res):
    atoms = {}
    for name in ("N", "CA", "C", "O"):
        if name not in res:
            return None
        atoms[name] = list(map(float, res[name].get_coord()))
    aa = protein_letters_3to1.get(res.get_resname().capitalize())
    if aa is None:
        return None
    return aa, atoms


def parse_complex(pdb_path, pep_chain, contact_cutoff, receptor_chains=None, require_contact=False):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("x", pdb_path)
    model = structure[0]

    pep_res, pro_res = [], []
    for chain in model:
        if chain.id != pep_chain and receptor_chains is not None and chain.id not in receptor_chains:
            continue
        for res in chain:
            if not is_aa(res, standard=True) or res.id[0] != " ":
                continue
            bb = residue_backbone(res)
            if bb is None:
                continue
            aa, atoms = bb
            item = {"aa": aa, "atoms": atoms, "chain": chain.id}
            if chain.id == pep_chain:
                pep_res.append(item)
            else:
                pro_res.append(item)

    if not pep_res or not pro_res:
        return None

    pep_ca = np.array([r["atoms"]["CA"] for r in pep_res], dtype=np.float32)
    pro_ca = np.array([r["atoms"]["CA"] for r in pro_res], dtype=np.float32)
    # (n_pro, n_pep) distances
    d = np.linalg.norm(pro_ca[:, None, :] - pep_ca[None, :, :], axis=-1)
    epitope = (d.min(axis=1) < contact_cutoff).astype(np.float32)
    if epitope.sum() == 0:
        if require_contact:
            return None
        # fall back to nearest 8 residues so pocket GCN is non-empty
        nearest = np.argsort(d.min(axis=1))[:8]
        epitope[nearest] = 1.0

    coords = {
        "N": [r["atoms"]["N"] for r in pro_res],
        "CA": [r["atoms"]["CA"] for r in pro_res],
        "C": [r["atoms"]["C"] for r in pro_res],
        "O": [r["atoms"]["O"] for r in pro_res],
    }
    return {
        "pep_seq": "".join(r["aa"] for r in pep_res),
        "pro_seq": "".join(r["aa"] for r in pro_res),
        "coords": coords,
        "epitope": epitope.tolist(),
    }
