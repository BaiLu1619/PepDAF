import torch


def validate_pocket_mask(mask, num_residues, name):
    if mask is None:
        raise ValueError(f"{name}: missing pocket mask. Supply interface annotations "
                         "or derive them from a bound protein-peptide structure.")
    invalid = f"{name}: pocket mask must contain one binary value per receptor residue."
    try:
        mask = torch.as_tensor(mask, dtype=torch.float64)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(invalid) from error
    if mask.shape != (num_residues,) or not ((mask == 0) | (mask == 1)).all():
        raise ValueError(invalid)
    if not mask.any():
        raise ValueError(f"{name}: pocket mask must select at least one receptor residue.")
    return mask.to(dtype=torch.float32)
