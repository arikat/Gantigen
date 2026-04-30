"""Dynamical similarity metrics: RMSIP and Bhattacharyya coefficient."""

from __future__ import annotations

import logging
from typing import Tuple, Dict

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


def compute_rmsip(modes_A: np.ndarray, modes_B: np.ndarray) -> float:
    """Compute Root Mean Square Inner Product (RMSIP) between two mode subspaces.

    RMSIP measures the overlap between two sets of normal modes:
        RMSIP = sqrt( (1/n) * sum_i sum_j (v_i · w_j)^2 )

    where v_i are modes from A, w_j are modes from B.

    RMSIP = 1.0 → identical mode subspaces
    RMSIP = 0.0 → orthogonal mode subspaces

    Parameters
    ----------
    modes_A : (3*n_residues, n_modes) array
        First set of mode eigenvectors
    modes_B : (3*n_residues, n_modes) array
        Second set of mode eigenvectors

    Returns
    -------
    rmsip : float
        RMSIP value in [0, 1]
    """
    if modes_A.shape != modes_B.shape:
        raise ValueError(
            f"Mode shapes must match: {modes_A.shape} vs {modes_B.shape}"
        )

    n_modes = modes_A.shape[1]

    # Inner products between all pairs of modes
    inner_products = np.dot(modes_A.T, modes_B)  # (n_modes, n_modes)

    # RMSIP formula
    rmsip_val = np.sqrt(np.sum(inner_products**2) / n_modes)

    return float(rmsip_val)


def compute_bhattacharyya(
    modes_A: np.ndarray,
    eigvals_A: np.ndarray,
    modes_B: np.ndarray,
    eigvals_B: np.ndarray,
) -> float:
    """Compute Bhattacharyya coefficient for mode distributions.

    Treats eigenvalues as defining a probability distribution over
    conformational space.

    BC closer to 1 → similar dynamics
    BC closer to 0 → different dynamics

    Parameters
    ----------
    modes_A, modes_B : (3*n_residues, n_modes) arrays
        Mode eigenvectors
    eigvals_A, eigvals_B : (n_modes,) arrays
        Mode eigenvalues

    Returns
    -------
    bc : float
        Bhattacharyya coefficient in [0, 1]
    """
    # Normalize eigenvalues to probability distributions
    p_A = eigvals_A / (eigvals_A.sum() + 1e-10)
    p_B = eigvals_B / (eigvals_B.sum() + 1e-10)

    # Bhattacharyya coefficient: sum of sqrt(p_A * p_B)
    bc = np.sum(np.sqrt(p_A * p_B))

    return float(bc)


def compute_rmsip_matrix(
    all_modes_data: Dict[str, Dict],
    strategy: str = 'length_stratified',
    min_length_match: bool = True,
) -> Tuple[np.ndarray, np.ndarray, list]:
    """Compute pairwise RMSIP matrix for all antibodies.

    Parameters
    ----------
    all_modes_data : dict
        Mapping pdb_id → {'eigenvectors', 'eigenvalues', 'length', ...}
    strategy : str
        'full' (all-vs-all) or 'length_stratified' (only same-length pairs)
    min_length_match : bool
        If True, only compute RMSIP for pairs with same CDR-H3 length

    Returns
    -------
    rmsip_matrix : (N, N) array
        Symmetric RMSIP similarity matrix
    length_matched : (N, N) boolean array
        Which pairs have the same CDR-H3 length
    pdb_ids : list of str
        Ordered PDB IDs corresponding to matrix rows/columns
    """
    pdb_ids = list(all_modes_data.keys())
    n = len(pdb_ids)

    rmsip_matrix = np.zeros((n, n), dtype=np.float32)
    length_matched = np.zeros((n, n), dtype=bool)

    logger.info(f"Computing RMSIP matrix for {n} antibodies (strategy: {strategy})")

    if strategy == 'length_stratified':
        # Group by CDR-H3 length for efficiency
        length_groups = {}
        for i, pdb_id in enumerate(pdb_ids):
            length = all_modes_data[pdb_id]['length']
            if length not in length_groups:
                length_groups[length] = []
            length_groups[length].append(i)

        logger.info(f"Found {len(length_groups)} length groups")

        # Compute RMSIP within each length group
        for length, indices in tqdm(length_groups.items(), desc="RMSIP by length"):
            for i_idx, i in enumerate(indices):
                pdb_i = pdb_ids[i]
                modes_i = all_modes_data[pdb_i]['eigenvectors']

                # Diagonal: perfect self-similarity
                rmsip_matrix[i, i] = 1.0
                length_matched[i, i] = True

                for j in indices[i_idx + 1:]:
                    pdb_j = pdb_ids[j]
                    modes_j = all_modes_data[pdb_j]['eigenvectors']

                    # Compute RMSIP
                    try:
                        rmsip_val = compute_rmsip(modes_i, modes_j)
                        rmsip_matrix[i, j] = rmsip_val
                        rmsip_matrix[j, i] = rmsip_val
                        length_matched[i, j] = True
                        length_matched[j, i] = True
                    except Exception as e:
                        logger.warning(f"RMSIP failed for {pdb_i} vs {pdb_j}: {e}")
                        rmsip_matrix[i, j] = 0.0
                        rmsip_matrix[j, i] = 0.0

    elif strategy == 'full':
        # Full all-vs-all (slow for large datasets)
        for i in tqdm(range(n), desc="Computing RMSIP"):
            pdb_i = pdb_ids[i]
            data_i = all_modes_data[pdb_i]
            modes_i = data_i['eigenvectors']
            length_i = data_i['length']

            rmsip_matrix[i, i] = 1.0
            length_matched[i, i] = True

            for j in range(i + 1, n):
                pdb_j = pdb_ids[j]
                data_j = all_modes_data[pdb_j]
                modes_j = data_j['eigenvectors']
                length_j = data_j['length']

                # Check length compatibility
                if min_length_match and length_i != length_j:
                    rmsip_matrix[i, j] = 0.0
                    rmsip_matrix[j, i] = 0.0
                    continue

                length_matched[i, j] = (length_i == length_j)
                length_matched[j, i] = (length_i == length_j)

                # Compute RMSIP
                try:
                    rmsip_val = compute_rmsip(modes_i, modes_j)
                    rmsip_matrix[i, j] = rmsip_val
                    rmsip_matrix[j, i] = rmsip_val
                except Exception as e:
                    logger.warning(f"RMSIP failed for {pdb_i} vs {pdb_j}: {e}")
                    rmsip_matrix[i, j] = 0.0
                    rmsip_matrix[j, i] = 0.0

    logger.info(f"RMSIP matrix computed: {n}×{n}, "
                f"{length_matched.sum()//2} length-matched pairs")

    return rmsip_matrix, length_matched, pdb_ids
