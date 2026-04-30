# Dynamics-Aware CDR Generation via Normal Mode Analysis

## Core Idea

Instead of just capturing static structures, use **normal mode analysis (NMA)** to characterize the intrinsic dynamics of antibody CDRs. Build a graph connecting antibodies by their dynamical similarity, then use these dynamics to guide CDR generation.

## Why This Matters

**CDR-H3 is intrinsically flexible:**
- Can adopt multiple conformations (conformational selection)
- Induced fit upon antigen binding
- Static PDB structure ≠ full conformational ensemble

**Current gantibody limitation:**
- Uses single Cα distance matrix → static snapshot
- NMR ensembles in SAbDab hint at dynamics, but we're not exploiting this

**Dynamics-aware approach:**
- Normal modes = collective motions (low-frequency, large-amplitude)
- RMSIP = similarity between mode subspaces
- Cluster antibodies by dynamics, not just structure
- Generate CDRs with specific dynamical signatures

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│            SAbDab Antibody Structures (~11K)                 │
└──────────────────────┬──────────────────────────────────────┘
                       │
         ┌─────────────▼──────────────┐
         │   Normal Mode Analysis      │
         │   (ProDy ANM for CDR-H3)   │
         │                             │
         │  Output: Top-10 modes per   │
         │          antibody structure │
         └─────────────┬───────────────┘
                       │
         ┌─────────────▼──────────────┐
         │  Pairwise Mode Similarity   │
         │                             │
         │  - RMSIP (mode overlap)     │
         │  - Bhattacharyya coefficient│
         │  - Correlation matrices     │
         └─────────────┬───────────────┘
                       │
         ┌─────────────▼──────────────┐
         │  Dynamics Similarity Graph  │
         │                             │
         │  Nodes: antibodies          │
         │  Edges: RMSIP > threshold   │
         │  Weights: dynamic similarity│
         └─────────────┬───────────────┘
                       │
         ┌─────────────▼──────────────┐
         │   Graph Clustering          │
         │   (Louvain / Spectral)     │
         │                             │
         │  Output: Dynamics clusters  │
         │  (rigid, flexible, hinge)   │
         └─────────────┬───────────────┘
                       │
         ┌─────────────▼──────────────┐
         │   CDR Generation            │
         │                             │
         │  Option A: Condition on     │
         │            dynamics cluster │
         │  Option B: Embed modes as   │
         │            features         │
         │  Option C: Flow-matching    │
         │            in mode space    │
         └─────────────────────────────┘
```

## Implementation Plan

### 1. Compute Normal Modes for All Antibodies

Use ProDy's Anisotropic Network Model (ANM):

```python
import prody as pr
import numpy as np

def compute_cdr_modes(pdb_path: str, cdr_residues: list[int], n_modes: int = 10):
    """Compute normal modes for CDR region.
    
    Parameters
    ----------
    pdb_path : Path to PDB/CIF file
    cdr_residues : Residue indices for CDR-H3 (e.g., 95-102 in Chothia)
    n_modes : Number of low-frequency modes to keep
    
    Returns
    -------
    modes : (n_modes, 3*n_residues) array of mode eigenvectors
    eigenvalues : (n_modes,) array of mode frequencies
    """
    # Parse structure
    structure = pr.parsePDB(pdb_path)
    cdr_atoms = structure.select(f'resnum {min(cdr_residues)} to {max(cdr_residues)} and name CA')
    
    # Build ANM (elastic network model)
    anm = pr.ANM('CDR-H3')
    anm.buildHessian(cdr_atoms, cutoff=13.0)  # 13Å cutoff for contacts
    anm.calcModes(n_modes=n_modes)
    
    # Extract eigenvectors (modes) and eigenvalues (frequencies)
    modes = anm.getEigvecs()  # shape: (3*N_atoms, n_modes)
    eigenvalues = anm.getEigvals()
    
    return modes, eigenvalues


def compute_all_modes(dataset, n_modes=10):
    """Compute modes for all antibodies in dataset."""
    all_modes = {}
    
    for i in tqdm(range(len(dataset))):
        meta = dataset.get_metadata(i)
        pdb_path = meta['pdb_path']
        
        try:
            modes, eigvals = compute_cdr_modes(pdb_path, cdr_residues, n_modes)
            all_modes[meta['pdb']] = {
                'modes': modes,
                'eigenvalues': eigvals,
                'flexibility': 1.0 / eigvals.sum(),  # total flexibility
            }
        except Exception as e:
            logger.warning(f"Failed to compute modes for {meta['pdb']}: {e}")
    
    return all_modes
```

### 2. Compute RMSIP (Root Mean Square Inner Product)

RMSIP measures overlap between two sets of normal modes:

```python
def rmsip(modes_A, modes_B):
    """Compute RMSIP between two sets of normal modes.
    
    RMSIP = sqrt( (1/n) * sum_i sum_j (v_i · w_j)^2 )
    
    where v_i are modes from A, w_j are modes from B.
    
    RMSIP = 1.0 → identical mode subspaces
    RMSIP = 0.0 → orthogonal mode subspaces
    """
    n_modes = modes_A.shape[1]
    
    # Inner products between all pairs of modes
    inner_products = np.dot(modes_A.T, modes_B)  # (n_modes, n_modes)
    
    # RMSIP formula
    rmsip_val = np.sqrt(np.sum(inner_products**2) / n_modes)
    
    return rmsip_val


def bhattacharyya_coefficient(modes_A, eigvals_A, modes_B, eigvals_B):
    """Compute Bhattacharyya coefficient for mode overlap.
    
    Treats modes as defining a probability distribution over conformational space.
    BC closer to 1 → similar dynamics
    BC closer to 0 → different dynamics
    """
    # Normalize eigenvalues to form probability distributions
    p_A = eigvals_A / eigvals_A.sum()
    p_B = eigvals_B / eigvals_B.sum()
    
    # Overlap integral (simplified: assume Gaussian around each mode)
    bc = np.sum(np.sqrt(p_A * p_B))
    
    return bc
```

### 3. Build Dynamics Similarity Graph

```python
import networkx as nx
from scipy.spatial.distance import squareform, pdist

def build_dynamics_graph(all_modes, rmsip_threshold=0.7):
    """Build graph where edges connect dynamically similar antibodies.
    
    Parameters
    ----------
    all_modes : dict mapping pdb_id → {'modes': ..., 'eigenvalues': ...}
    rmsip_threshold : minimum RMSIP to create an edge
    
    Returns
    -------
    G : networkx graph with nodes=antibodies, edges=dynamic similarity
    """
    pdb_ids = list(all_modes.keys())
    n = len(pdb_ids)
    
    # Compute pairwise RMSIP matrix
    rmsip_matrix = np.zeros((n, n))
    bhatt_matrix = np.zeros((n, n))
    
    for i in tqdm(range(n)):
        for j in range(i+1, n):
            modes_i = all_modes[pdb_ids[i]]['modes']
            modes_j = all_modes[pdb_ids[j]]['modes']
            eigvals_i = all_modes[pdb_ids[i]]['eigenvalues']
            eigvals_j = all_modes[pdb_ids[j]]['eigenvalues']
            
            # Align mode spaces if different lengths
            # (only possible if both have same number of Cα atoms)
            if modes_i.shape[0] == modes_j.shape[0]:
                rmsip_val = rmsip(modes_i, modes_j)
                bhatt_val = bhattacharyya_coefficient(modes_i, eigvals_i, modes_j, eigvals_j)
                
                rmsip_matrix[i, j] = rmsip_val
                rmsip_matrix[j, i] = rmsip_val
                bhatt_matrix[i, j] = bhatt_val
                bhatt_matrix[j, i] = bhatt_val
    
    # Build graph
    G = nx.Graph()
    
    # Add nodes with attributes
    for i, pdb_id in enumerate(pdb_ids):
        G.add_node(pdb_id, 
                   flexibility=all_modes[pdb_id]['flexibility'],
                   modes=all_modes[pdb_id]['modes'])
    
    # Add edges for similar dynamics
    for i in range(n):
        for j in range(i+1, n):
            if rmsip_matrix[i, j] >= rmsip_threshold:
                G.add_edge(pdb_ids[i], pdb_ids[j],
                          rmsip=rmsip_matrix[i, j],
                          bhattacharyya=bhatt_matrix[i, j])
    
    logger.info(f"Built dynamics graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    return G, rmsip_matrix, bhatt_matrix
```

### 4. Cluster by Dynamics

```python
from sklearn.cluster import SpectralClustering
import community as community_louvain  # python-louvain

def cluster_by_dynamics(G, method='louvain', n_clusters=10):
    """Cluster antibodies by dynamical similarity.
    
    Parameters
    ----------
    G : dynamics similarity graph
    method : 'louvain' or 'spectral'
    n_clusters : number of clusters (only for spectral)
    
    Returns
    -------
    clusters : dict mapping pdb_id → cluster_id
    """
    if method == 'louvain':
        # Louvain community detection (automatically finds number of clusters)
        clusters = community_louvain.best_partition(G, weight='rmsip')
    
    elif method == 'spectral':
        # Spectral clustering on RMSIP similarity matrix
        nodes = list(G.nodes())
        adj_matrix = nx.to_numpy_array(G, weight='rmsip')
        
        sc = SpectralClustering(n_clusters=n_clusters, affinity='precomputed')
        labels = sc.fit_predict(adj_matrix)
        
        clusters = {nodes[i]: labels[i] for i in range(len(nodes))}
    
    # Analyze clusters
    cluster_stats = {}
    for cluster_id in set(clusters.values()):
        members = [pdb for pdb, c in clusters.items() if c == cluster_id]
        avg_flex = np.mean([G.nodes[pdb]['flexibility'] for pdb in members])
        
        cluster_stats[cluster_id] = {
            'size': len(members),
            'avg_flexibility': avg_flex,
            'members': members,
        }
    
    logger.info(f"Found {len(cluster_stats)} dynamics clusters")
    for cid, stats in cluster_stats.items():
        logger.info(f"  Cluster {cid}: {stats['size']} antibodies, avg_flex={stats['avg_flexibility']:.3f}")
    
    return clusters, cluster_stats
```

### 5. Integrate with CDR Generation

**Option A: Condition Generator on Dynamics Cluster**

```python
class DynamicsAwareGenerator(AntibodyGenerator):
    """Generator conditioned on both antigen AND dynamics cluster."""
    
    def __init__(self, checkpoint_path, dataset_h5_path, dynamics_graph_path, device=None):
        super().__init__(checkpoint_path, dataset_h5_path, device)
        
        # Load dynamics graph and clusters
        self.dynamics_graph = nx.read_gpickle(dynamics_graph_path)
        self.clusters = cluster_by_dynamics(self.dynamics_graph)
    
    def generate_with_dynamics(
        self,
        antigen_condition: np.ndarray,
        target_dynamics: str = "flexible",  # "rigid", "flexible", "hinge"
        n: int = 100,
    ):
        """Generate antibodies with specific dynamical properties.
        
        Parameters
        ----------
        target_dynamics : "rigid" | "flexible" | "hinge" | cluster_id
        """
        # Find cluster corresponding to target dynamics
        if target_dynamics == "flexible":
            cluster_id = max(self.cluster_stats, key=lambda c: self.cluster_stats[c]['avg_flexibility'])
        elif target_dynamics == "rigid":
            cluster_id = min(self.cluster_stats, key=lambda c: self.cluster_stats[c]['avg_flexibility'])
        else:
            cluster_id = int(target_dynamics)
        
        # Get antibodies from this cluster
        cluster_members = self.cluster_stats[cluster_id]['members']
        
        # Use FAISS to find nearest neighbors within this cluster
        # (restrict search to cluster members)
        cluster_indices = [self.dataset.pdb_to_idx[pdb] for pdb in cluster_members]
        
        # Generate normally, but decode only from cluster members
        cond = torch.tensor(antigen_condition, dtype=torch.float32).to(self.device).unsqueeze(0).expand(n, -1)
        z = torch.randn(n, self.noise_dim, device=self.device)
        fake_reprs = self.generator(z, cond)
        
        # Nearest neighbor search within cluster
        cluster_faiss_index = self._build_cluster_index(cluster_indices)
        _, indices = cluster_faiss_index.search(fake_reprs.cpu().numpy(), 1)
        
        # Decode and return
        sequences = [self.dataset.get_metadata(cluster_indices[idx])['antibody_seq'] for idx in indices]
        
        return sequences
```

**Option B: Mode-Based Features**

Embed normal modes as additional features alongside structure:

```python
def extract_mode_features(modes, eigenvalues, n_features=20):
    """Convert normal modes to fixed-size feature vector.
    
    Returns
    -------
    features : (n_features,) array
        - eigenvalues[:10]: mode frequencies
        - collectivity[:5]: how collective each mode is
        - mode_correlations[:5]: correlation between top modes
    """
    features = []
    
    # Top eigenvalues (flexibility along each mode)
    features.extend(eigenvalues[:10])
    
    # Collectivity of each mode (how many atoms participate)
    for i in range(5):
        mode = modes[:, i].reshape(-1, 3)  # reshape to (n_atoms, 3)
        collectivity = (np.sum(np.linalg.norm(mode, axis=1))**2) / np.sum(np.linalg.norm(mode, axis=1)**2)
        features.append(collectivity)
    
    # Correlation between top modes
    for i in range(5):
        for j in range(i+1, 5):
            corr = np.abs(np.dot(modes[:, i], modes[:, j]))
            features.append(corr)
    
    return np.array(features[:n_features])


# Modify preprocessing to include mode features
STRUCTURAL_DIM = 70  # existing
MODE_DIM = 20  # new
REPR_DIM = EMBEDDING_DIM + STRUCTURAL_DIM + MODE_DIM  # 960 + 70 + 20 = 1050
```

**Option C: Flow-Matching in Mode Space**

Most sophisticated: generate in the space of normal modes, not Cartesian coordinates.

```python
class ModeSpaceFlowMatching:
    """Flow-matching model that generates antibody dynamics."""
    
    def sample_mode_trajectory(self, antigen_modes, n_steps=100):
        """Generate CDR-H3 modes conditioned on antigen dynamics.
        
        Flow: noise → realistic mode subspace
        
        Returns
        -------
        cdr_modes : (3*n_residues, n_modes) array
        """
        # Start from Gaussian noise in mode space
        x_t = torch.randn(self.mode_dim)
        
        # Flow from t=1 (noise) to t=0 (data)
        for t in reversed(np.linspace(0, 1, n_steps)):
            # Velocity field conditioned on antigen modes
            v_t = self.flow_net(x_t, antigen_modes, t)
            
            # Euler step
            x_t = x_t + v_t * (1.0 / n_steps)
        
        # x_0 is now a realistic mode subspace
        cdr_modes = x_t
        
        return cdr_modes
    
    def mode_to_structure(self, modes, mean_structure):
        """Convert mode amplitudes to 3D coordinates.
        
        Sample along modes to generate conformational ensemble.
        """
        coords = mean_structure.copy()
        
        for i, mode in enumerate(modes.T):
            amplitude = np.random.normal(0, 1.0 / (eigenvalues[i] + 1e-6))
            coords += amplitude * mode.reshape(-1, 3)
        
        return coords
```

## Advantages of Dynamics-Aware Approach

1. **Captures CDR-H3 flexibility**: Not just one structure, but an ensemble
2. **Physics-informed**: Normal modes are based on elastic network mechanics
3. **Interpretable clusters**: "rigid" vs "flexible" vs "hinge-like" dynamics
4. **Leverages NMR data**: Multiple NMR models → rich dynamics information
5. **Better generalization**: Dynamics may transfer better across antigens than static structure

## Data You Already Have

**NMR ensembles in SAbDab:**
- 10-20 conformational models per structure
- Perfect for validating mode predictions
- Current code treats each model separately—could aggregate into dynamics signature

**Example:**
```python
# Current: process each NMR model independently
for model_idx in range(n_models):
    coords = extract_ca_coords(structure, chain, model_idx)
    features = structural_features(coords)

# New: aggregate into dynamics representation
all_coords = [extract_ca_coords(structure, chain, i) for i in range(n_models)]
ensemble_modes = compute_ensemble_modes(all_coords)  # PCA on ensemble
```

## Implementation Roadmap

**Phase 1: Mode computation & clustering (1-2 weeks)**
1. Add ProDy to dependencies
2. Compute ANM for all SAbDab antibodies (focus on CDR-H3)
3. Build RMSIP matrix and dynamics graph
4. Cluster into "rigid" / "flexible" / "intermediate"

**Phase 2: Mode-based features (1 week)**
1. Extract 20-dim mode features per antibody
2. Concatenate with existing structural features (70-dim)
3. Retrain WGAN-GP with 1050-dim representations

**Phase 3: Dynamics-conditioned generation (1 week)**
1. Add `--dynamics` flag to generate command
2. User specifies: `--dynamics flexible` or `--dynamics rigid`
3. Generator outputs CDRs with matching dynamical signature

**Phase 4: Flow-matching in mode space (research)**
1. Train flow model on normal mode subspaces
2. Generate mode coefficients → reconstruct 3D ensemble
3. Validate with MD simulations or NMR data

## Quick Start Code

```python
# Install ProDy
pip install prody

# Compute modes for one antibody
import prody as pr

pdb = pr.parsePDB('1hzh')  # example antibody
cdr_h3 = pdb.select('resnum 95 to 102 and name CA')

anm = pr.ANM('CDR-H3')
anm.buildHessian(cdr_h3)
anm.calcModes(n_modes=10)

# Visualize first mode
pr.writeNMD('cdr_h3_modes.nmd', anm, cdr_h3)
# Open in NMWiz (VMD plugin) or PyMOL
```

## Key Papers

- **Normal Mode Analysis**: Bahar et al., "Normal mode analysis of biomolecular structures" (2010)
- **RMSIP for proteins**: Amadei et al., "Essential dynamics of proteins" (1993)
- **Antibody flexibility**: Weitzner et al., "Modeling and docking of antibody structures" (2017)
- **Graph-based protein dynamics**: Vishveshwara et al., "Protein structure networks" (2009)

## Next Steps

Want me to implement Phase 1 (mode computation & clustering)? This would:
1. Add ProDy integration to gantibody
2. Compute modes for a subset of SAbDab structures
3. Build the RMSIP graph and visualize clusters
4. Show you the "rigid" vs "flexible" antibody families
