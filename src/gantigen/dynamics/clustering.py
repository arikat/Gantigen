"""Cluster antibodies by dynamical similarity."""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def cluster_by_dynamics(
    graph: 'networkx.Graph',
    method: str = 'louvain',
    n_clusters: int = 10,
) -> Tuple[Dict[str, int], Dict[int, Dict]]:
    """Cluster antibodies by dynamical similarity.

    Parameters
    ----------
    graph : networkx.Graph
        Dynamics similarity graph
    method : str
        'louvain' (auto-determines clusters) or 'spectral' (requires n_clusters)
    n_clusters : int
        Number of clusters for spectral clustering

    Returns
    -------
    clusters : dict
        Mapping pdb_id → cluster_id
    cluster_stats : dict
        Statistics for each cluster (size, avg_flexibility, members, label)
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError(
            "NetworkX is required. Install with: pip install 'gantigen[dynamics]'"
        )

    if method == 'louvain':
        try:
            import community as community_louvain
        except ImportError:
            raise ImportError(
                "python-louvain is required for Louvain clustering. "
                "Install with: pip install 'gantigen[dynamics]'"
            )

        # Louvain community detection
        clusters = community_louvain.best_partition(graph, weight='rmsip')
        logger.info(f"Louvain clustering found {max(clusters.values()) + 1} communities")

    elif method == 'spectral':
        try:
            from sklearn.cluster import SpectralClustering
        except ImportError:
            raise ImportError(
                "scikit-learn is required for spectral clustering. "
                "Install with: pip install 'gantigen[dynamics]'"
            )

        # Convert graph to adjacency matrix
        nodes = list(graph.nodes())
        adj_matrix = nx.to_numpy_array(graph, nodelist=nodes, weight='rmsip')

        # Spectral clustering
        sc = SpectralClustering(
            n_clusters=n_clusters,
            affinity='precomputed',
            assign_labels='kmeans',
        )
        labels = sc.fit_predict(adj_matrix)

        # Convert to dict
        clusters = {nodes[i]: int(labels[i]) for i in range(len(nodes))}
        logger.info(f"Spectral clustering assigned {n_clusters} clusters")

    else:
        raise ValueError(f"Unknown clustering method: {method}")

    # Compute cluster statistics
    cluster_stats = {}
    for cluster_id in set(clusters.values()):
        members = [pdb for pdb, c in clusters.items() if c == cluster_id]

        # Get flexibility values for members
        flexibilities = [graph.nodes[pdb]['flexibility'] for pdb in members]
        avg_flex = float(np.mean(flexibilities))
        std_flex = float(np.std(flexibilities))

        # Label cluster based on flexibility
        if avg_flex < 0.05:
            label = "rigid"
        elif avg_flex > 0.15:
            label = "flexible"
        else:
            label = "intermediate"

        cluster_stats[cluster_id] = {
            'size': len(members),
            'avg_flexibility': avg_flex,
            'std_flexibility': std_flex,
            'label': label,
            'members': members,
        }

    logger.info("Cluster statistics:")
    for cid, stats in sorted(cluster_stats.items()):
        logger.info(
            f"  Cluster {cid}: {stats['size']} members, "
            f"flexibility={stats['avg_flexibility']:.4f} ± {stats['std_flexibility']:.4f}, "
            f"label={stats['label']}"
        )

    return clusters, cluster_stats
