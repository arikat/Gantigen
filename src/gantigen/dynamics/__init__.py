"""Dynamics-aware antibody analysis using normal mode analysis.

This module provides tools for characterizing antibody CDR-H3 dynamics through
normal mode analysis, computing dynamical similarity via RMSIP, and clustering
antibodies by their dynamical properties.
"""

from gantigen.dynamics.modes import (
    extract_cdr_h3_coords,
    compute_antibody_modes,
)
from gantigen.dynamics.features import extract_mode_features
from gantigen.dynamics.similarity import (
    compute_rmsip,
    compute_rmsip_matrix,
    compute_bhattacharyya,
)
from gantigen.dynamics.graph import build_dynamics_graph
from gantigen.dynamics.clustering import cluster_by_dynamics

__all__ = [
    "extract_cdr_h3_coords",
    "compute_antibody_modes",
    "extract_mode_features",
    "compute_rmsip",
    "compute_rmsip_matrix",
    "compute_bhattacharyya",
    "build_dynamics_graph",
    "cluster_by_dynamics",
]
