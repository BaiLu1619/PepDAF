from pepdaf.amnet.constants import *
import torch
from torch_geometric.data import Data


def load_cached_embedding(path, expected_len, name):
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.is_tensor(tensor) or tensor.ndim != 2 or tensor.shape[0] != expected_len:
        raise ValueError(f"{name}: embedding must have shape ({expected_len}, dim), got {getattr(tensor, 'shape', None)}")
    return tensor


def featurize_peptide_graph(peptide, name=None):

    with torch.no_grad():
        seq = torch.as_tensor([LETTER_TO_NUM[a] for a in peptide['seq']], dtype=torch.long)
        ids = torch.as_tensor(peptide['ids'], dtype=torch.float)
        emb = load_cached_embedding(peptide['embed'], len(peptide['seq']), name or peptide['seq'])

        num_nodes = len(peptide['seq'])
        edge_index = []
        for i in range(num_nodes - 1):
            edge_index.append([i, i + 1])
            edge_index.append([i + 1, i])
        edge_index = torch.tensor(edge_index, dtype=torch.long).t()

        data = Data(x=seq, edge_index=edge_index, 
                    ids=ids, emb=emb, name=name)
    return data
