"""Extract fixed-size feature vectors from normal modes."""

from __future__ import annotations

import numpy as np

# Default mode feature dimension
MODE_FEATURE_DIM = 20


def extract_mode_features(
    eigenvectors: np.ndarray,
    eigenvalues: np.ndarray,
    collectivity: np.ndarray,
    n_features: int = MODE_FEATURE_DIM,
) -> np.ndarray:
    """Extract fixed-size feature vector from normal modes.

    Feature composition (20-dim by default):
    - [0:10]  : Normalized eigenvalues (mode frequencies)
    - [10:15] : Collectivity of top 5 modes
    - [15:20] : Overlap between consecutive modes

    Parameters
    ----------
    eigenvectors : (3*n_residues, n_modes) array
        Mode eigenvectors
    eigenvalues : (n_modes,) array
        Mode eigenvalues (frequencies)
    collectivity : (n_modes,) array
        Brüschweiler collectivity index
    n_features : int
        Target feature dimension (default: 20)

    Returns
    -------
    features : (n_features,) array
        Fixed-size mode feature vector
    """
    features = []

    # Top 10 normalized eigenvalues
    # Normalize by sum for scale invariance
    eigvals_normalized = eigenvalues[:10] / (eigenvalues.sum() + 1e-10)
    features.extend(eigvals_normalized)

    # Top 5 collectivity values
    features.extend(collectivity[:5])

    # Overlap between consecutive modes (5 values for modes 0-5)
    n_modes = min(6, eigenvectors.shape[1])
    for i in range(n_modes - 1):
        overlap = np.abs(np.dot(eigenvectors[:, i], eigenvectors[:, i+1]))
        features.append(overlap)

    # Convert to array
    features = np.array(features, dtype=np.float32)

    # Pad or truncate to n_features
    if len(features) < n_features:
        features = np.pad(features, (0, n_features - len(features)), constant_values=0)
    elif len(features) > n_features:
        features = features[:n_features]

    return features


def compute_flexibility(eigenvalues: np.ndarray) -> float:
    """Compute overall flexibility from eigenvalues.

    Flexibility is inversely proportional to the sum of eigenvalues
    (stiffer systems have higher eigenvalues).

    Parameters
    ----------
    eigenvalues : (n_modes,) array
        Mode eigenvalues

    Returns
    -------
    flexibility : float
        Flexibility metric (higher = more flexible)
    """
    return 1.0 / (eigenvalues.sum() + 1e-10)


def compute_mode_overlap(modes_A: np.ndarray, modes_B: np.ndarray) -> np.ndarray:
    """Compute overlap matrix between two sets of modes.

    Parameters
    ----------
    modes_A : (3*n_residues, n_modes) array
        First set of mode eigenvectors
    modes_B : (3*n_residues, n_modes) array
        Second set of mode eigenvectors

    Returns
    -------
    overlap : (n_modes, n_modes) array
        Matrix of inner products between modes
    """
    return np.abs(np.dot(modes_A.T, modes_B))
