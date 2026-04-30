"""Normal mode analysis for antibody CDR-H3 regions using ProDy."""

from __future__ import annotations

import logging
from typing import Tuple, Optional

import numpy as np

logger = logging.getLogger(__name__)


def extract_cdr_h3_coords(
    structure,
    chain_id: str,
    ab_sequence: str,
    model_idx: int = 0,
    scheme: str = "imgt",
) -> Tuple[Optional[np.ndarray], Optional[list], Optional[list]]:
    """Extract CDR-H3 Cα coordinates from antibody structure.

    Uses ANARCI to number the antibody sequence and maps IMGT positions 105-117
    to structure residue indices.

    Parameters
    ----------
    structure : Bio.PDB.Structure
        BioPython structure object
    chain_id : str
        Heavy chain identifier
    ab_sequence : str
        Full antibody heavy chain sequence
    model_idx : int
        Model index (for NMR ensembles)
    scheme : str
        Numbering scheme ('imgt', 'chothia', 'kabat')

    Returns
    -------
    coords : (n_residues, 3) array or None
        CDR-H3 Cα coordinates
    imgt_positions : list of int or None
        IMGT position numbers for extracted residues
    structure_indices : list of int or None
        Structure residue numbers
    """
    from gantigen.cdr import number_sequence
    from Bio.PDB.Polypeptide import is_aa

    # Number the antibody sequence
    result = number_sequence(ab_sequence, scheme=scheme)
    if not result:
        logger.warning(f"ANARCI numbering failed for chain {chain_id}")
        return None, None, None

    numbering = result['numbering']

    # Build position map: IMGT position → sequence index
    imgt_to_seq_idx = {}
    seq_idx = 0
    for (pos_num, insertion), aa in numbering:
        if aa != '-':
            imgt_to_seq_idx[pos_num] = seq_idx
            seq_idx += 1

    # Extract CDR-H3 positions (IMGT 105-117)
    cdr_h3_ranges = {
        'imgt': (105, 117),
        'chothia': (95, 102),
        'kabat': (95, 102),
    }

    start, end = cdr_h3_ranges.get(scheme, (105, 117))
    cdr_h3_seq_indices = []
    cdr_h3_imgt_positions = []

    for imgt_pos in range(start, end + 1):
        if imgt_pos in imgt_to_seq_idx:
            cdr_h3_seq_indices.append(imgt_to_seq_idx[imgt_pos])
            cdr_h3_imgt_positions.append(imgt_pos)

    if not cdr_h3_seq_indices:
        logger.warning(f"No CDR-H3 residues found for chain {chain_id}")
        return None, None, None

    # Map sequence indices to structure residues
    try:
        model = structure[model_idx]
        chain = model[chain_id]
    except (KeyError, IndexError):
        logger.warning(f"Chain {chain_id} not found in structure")
        return None, None, None

    structure_residues = [r for r in chain.get_residues() if is_aa(r, standard=True)]

    coords = []
    structure_indices = []
    for seq_idx in cdr_h3_seq_indices:
        if seq_idx < len(structure_residues):
            res = structure_residues[seq_idx]
            if 'CA' in res:
                coords.append(res['CA'].get_vector().get_array())
                structure_indices.append(res.get_id()[1])

    if not coords or len(coords) < 5:
        logger.warning(f"CDR-H3 too short ({len(coords)} residues) for chain {chain_id}")
        return None, None, None

    return np.array(coords, dtype=np.float32), cdr_h3_imgt_positions, structure_indices


def compute_antibody_modes(
    coords: np.ndarray,
    n_modes: int = 10,
    cutoff: float = 13.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normal modes for CDR-H3 using ProDy ANM.

    Parameters
    ----------
    coords : (n_residues, 3) array
        CDR-H3 Cα coordinates
    n_modes : int
        Number of low-frequency modes to compute
    cutoff : float
        ANM cutoff distance in Ångstroms (default: 13.0)

    Returns
    -------
    eigenvectors : (3*n_residues, n_modes) array
        Mode eigenvectors (normalized)
    eigenvalues : (n_modes,) array
        Mode eigenvalues (frequencies)
    collectivity : (n_modes,) array
        Brüschweiler collectivity index for each mode

    Raises
    ------
    ImportError
        If ProDy is not installed
    ValueError
        If ANM computation fails
    """
    try:
        import prody as pr
    except ImportError:
        raise ImportError(
            "ProDy is required for normal mode analysis. "
            "Install with: pip install 'gantigen[dynamics]'"
        )

    n_residues = coords.shape[0]

    # Create ProDy AtomGroup
    atoms = pr.AtomGroup('CDR-H3')
    atoms.setCoords(coords)
    atoms.setNames(['CA'] * n_residues)
    atoms.setResnames(['GLY'] * n_residues)  # Dummy residue names
    atoms.setResnums(np.arange(n_residues))

    # Build ANM
    anm = pr.ANM('CDR-H3')
    anm.buildHessian(atoms, cutoff=cutoff)

    # Calculate modes
    anm.calcModes(n_modes=n_modes)

    # Extract results
    eigenvectors = anm.getEigvecs()  # (3*n_residues, n_modes)
    eigenvalues = anm.getEigvals()   # (n_modes,)

    if eigenvectors is None or eigenvalues is None:
        raise ValueError("ANM mode calculation failed (singular Hessian)")

    # Compute collectivity for each mode (Brüschweiler index)
    collectivity = np.zeros(n_modes, dtype=np.float32)
    for i in range(n_modes):
        mode_vec = eigenvectors[:, i].reshape(-1, 3)  # (n_residues, 3)
        atom_displacements = np.linalg.norm(mode_vec, axis=1)  # (n_residues,)

        # Normalize to probability distribution
        p = atom_displacements**2
        p /= (p.sum() + 1e-10)

        # Shannon entropy
        entropy = -np.sum(p * np.log(p + 1e-10))

        # Collectivity: exp(entropy) / N
        collectivity[i] = np.exp(entropy) / n_residues

    return eigenvectors.astype(np.float32), eigenvalues.astype(np.float32), collectivity
