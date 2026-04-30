"""Build dynamics similarity graph from RMSIP matrix."""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)


def build_dynamics_graph(
    rmsip_matrix: np.ndarray,
    pdb_ids: list[str],
    all_modes_data: Dict[str, Dict],
    threshold: float = 0.7,
) -> 'networkx.Graph':
    """Build NetworkX graph from RMSIP similarity matrix.

    Nodes represent antibodies, edges connect antibodies with RMSIP > threshold.

    Parameters
    ----------
    rmsip_matrix : (N, N) array
        Symmetric RMSIP similarity matrix
    pdb_ids : list of str
        PDB IDs corresponding to matrix rows/columns
    all_modes_data : dict
        Mapping pdb_id → {'eigenvalues', 'eigenvectors', 'collectivity', 'length'}
    threshold : float
        Minimum RMSIP to create an edge (default: 0.7)

    Returns
    -------
    G : networkx.Graph
        Dynamics similarity graph with node and edge attributes
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError(
            "NetworkX is required for graph construction. "
            "Install with: pip install 'gantigen[dynamics]'"
        )

    n = len(pdb_ids)
    G = nx.Graph()

    # Add nodes with attributes
    for i, pdb_id in enumerate(pdb_ids):
        data = all_modes_data[pdb_id]

        # Compute flexibility (inverse of sum of eigenvalues)
        flexibility = 1.0 / (data['eigenvalues'].sum() + 1e-10)

        # Average collectivity across top modes
        avg_collectivity = float(data['collectivity'][:5].mean())

        G.add_node(
            pdb_id,
            flexibility=float(flexibility),
            cdr_h3_length=data['length'],
            avg_collectivity=avg_collectivity,
        )

    # Add edges for similar dynamics
    edge_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            rmsip_val = rmsip_matrix[i, j]

            if rmsip_val >= threshold:
                G.add_edge(
                    pdb_ids[i],
                    pdb_ids[j],
                    rmsip=float(rmsip_val),
                )
                edge_count += 1

    logger.info(
        f"Built dynamics graph: {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges (RMSIP ≥ {threshold})"
    )

    return G
