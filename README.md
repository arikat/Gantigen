# gantigen

Structure-aware antibody sequence generation using a Conditional Wasserstein GAN
with Gradient Penalty (CWGAN-GP).

Given an antigen protein sequence, **gantigen** generates candidate antibody
sequences ranked by a learned critic score. The model is trained on
antibody–antigen complexes from [SAbDab](https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/)
and combines [AMPLIFY](https://huggingface.co/chandar-lab/AMPLIFY_350M) protein
language model embeddings with structural features derived from PDB/CIF
Cα distance matrices.

**New:** 
- **Dynamics-aware generation**: Normal mode analysis to capture CDR-H3 flexibility and cluster antibodies by dynamics
- **CDR-focused design**: Extract CDRs and graft onto germline frameworks for improved developability

## Installation

```bash
pip install .
```

For development:

```bash
pip install -e ".[dev]"
```

## Quick start

```bash
# 1. Download antibody–antigen data from SAbDab + RCSB PDB
gantigen download --output-dir ./data

# 2. Compute AMPLIFY embeddings and structural features
gantigen preprocess --data-dir ./data --extract-cdrs --device cuda

# 3. Train the conditional WGAN-GP
gantigen train --data-dir ./data --epochs 200 --device cuda

# 4. Generate antibody candidates for a target antigen
gantigen generate \
    --antigen "MFVFLVLLPLVSS..." \
    --checkpoint ./data/checkpoints/latest.pt \
    --dataset ./data/dataset.h5 \
    --n 100 \
    --output results.csv

# 5. (Optional) Generate with CDRs grafted onto a specific germline
gantigen generate \
    --antigen "MFVFLVLLPLVSS..." \
    --checkpoint ./data/checkpoints/latest.pt \
    --dataset ./data/dataset.h5 \
    --germline "IGHV1-69*01" \
    --n 100 \
    --output results_grafted.csv
```

See **Training Workflows** below for detailed options including dynamics-aware generation.

## Training Workflows

### Option 1: Standard Training (Production-Ready)

Structure-aware generation with CDR extraction and germline grafting:

```bash
# 1. Download data
gantigen download --output-dir ./data

# 2. Preprocess with CDR extraction
gantigen preprocess \
    --data-dir ./data \
    --extract-cdrs \
    --device cuda \
    --batch-size 8

# 3. Train
gantigen train \
    --data-dir ./data \
    --epochs 200 \
    --device cuda

# 4. Generate with germline grafting
gantigen generate \
    --antigen "YOUR_ANTIGEN_SEQUENCE" \
    --checkpoint ./data/checkpoints/latest.pt \
    --dataset ./data/dataset.h5 \
    --n 100 \
    --output results.csv \
    --germline "IGHV1-69*01"
```

**What works:**
- CDR extraction with ANARCI (`--extract-cdrs`)
- CDR grafting onto germlines (`--germline`)
- Structure features (1030-dim: 960 AMPLIFY + 70 structural)
- Full heavy-chain or CDR-grafted outputs

### Option 2: Dynamics-Aware Pipeline (Experimental)

Normal mode analysis for CDR-H3 flexibility. The infrastructure is implemented but **mode features are not yet integrated into the model**:

```bash
# 1-2. Preprocess with mode computation
gantigen preprocess \
    --data-dir ./data \
    --extract-cdrs \
    --compute-modes \
    --modes-n-modes 10 \
    --modes-cutoff 13.0 \
    --device cuda

# 3. Analyze dynamics
gantigen analyze-dynamics \
    --data-dir ./data \
    --rmsip-threshold 0.7 \
    --clustering-method louvain \
    --strategy length_stratified

# 4. Train (same as standard - mode features not yet added to model)
gantigen train --data-dir ./data --epochs 200 --device cuda

# 5. Generate (no dynamics conditioning yet)
gantigen generate \
    --antigen "YOUR_ANTIGEN_SEQUENCE" \
    --checkpoint ./data/checkpoints/latest.pt \
    --dataset ./data/dataset.h5 \
    --n 100 \
    --output results.csv
```

**Current status:**
- ✅ Normal mode computation (`--compute-modes`)
- ✅ Dynamics clustering (`analyze-dynamics` command)
- ✅ RMSIP similarity matrix and graph construction
- ⏳ Mode features (20-dim) **not yet added to REPR_DIM** (still 1030-dim, not 1050-dim)
- ⏳ Generator/Critic **don't use mode features yet**
- ⏳ No `--dynamics` flag in generate command

**To fully enable dynamics-aware generation:**
1. Update `REPR_DIM` to include MODE_DIM (20) → 1050-dim total
2. Modify preprocessing to append mode features to representations
3. Retrain model with new 1050-dim representations
4. Add dynamics conditioning to generate command

For production work, **use Option 1**. The dynamics pipeline is research-ready but requires model retraining to be functional.

## Architecture

| Component | Details |
|---|---|
| Data source | SAbDab (protein-antigen complexes) |
| Embeddings | AMPLIFY 350M (960-dim mean-pooled) |
| Structure | Cα distance matrix → spectral + statistical features (~70-dim) |
| Dynamics | ProDy ANM normal modes → mode features (20-dim, optional) |
| Generator | FC layers: z(128) + antigen(1030) → antibody(1030) |
| Critic | FC layers: antibody(1030) + antigen(1030) → score |
| Decoding | FAISS nearest-neighbor against training antibody index |
| CDR extraction | ANARCI with IMGT/Chothia/Kabat numbering schemes |
| Germline grafting | 7 human IGHV germlines (IGHV1-69, IGHV3-23, etc.) |
| Dynamics clustering | RMSIP similarity + Louvain clustering |

## Features

- **Structure-aware**: Combines sequence embeddings with 3D structural features
- **Dynamics-aware**: Normal mode analysis captures CDR-H3 flexibility and conformational dynamics
- **CDR-focused design**: Extract CDRs and graft onto germline frameworks
- **Germline selection**: Choose from 7 common human IGHV germlines
- **Naturalness scoring**: Rank candidates by similarity to known antibodies
- **Dynamics clustering**: Group antibodies into rigid vs. flexible families using RMSIP similarity
- **Checkpoint-based preprocessing**: Resume from crashes without losing work
- **Batch processing**: GPU-accelerated AMPLIFY embeddings with caching

## CDR Grafting

Generate antibody CDRs and graft them onto well-characterized human germline frameworks:

```python
from gantigen.cdr import extract_cdrs
from gantigen.germline import graft_cdrs_from_cdr_object, list_germlines

# Available germlines
print(list_germlines())
# ['IGHV1-69*01', 'IGHV1-18*01', 'IGHV3-23*01', ...]

# Extract CDRs from a sequence
cdrs = extract_cdrs(antibody_sequence)
print(f"CDR-H3: {cdrs.cdr3}")

# Graft onto IGHV1-69 framework
grafted = graft_cdrs_from_cdr_object(cdrs, germline_name="IGHV1-69*01")
print(f"Full VH: {grafted.full_sequence}")
```

This allows combining AI-generated CDRs with natural frameworks for improved developability.

## Dynamics Analysis (Experimental)

Analyze antibody CDR-H3 flexibility using normal mode analysis and cluster by dynamical similarity:

```bash
# Compute normal modes during preprocessing
gantigen preprocess --data-dir ./data --compute-modes --extract-cdrs --device cuda

# Analyze dynamics: compute RMSIP matrix and cluster antibodies
gantigen analyze-dynamics --data-dir ./data --rmsip-threshold 0.7

# Outputs:
# - dynamics_modes.h5: Full mode data (eigenvectors, eigenvalues, collectivity)
# - dynamics_rmsip.h5: RMSIP similarity matrix
# - dynamics_graph.gpickle: NetworkX graph connecting similar dynamics
# - dynamics_clusters.json: Cluster assignments (rigid/flexible/intermediate)
```

**What's computed:**
- **Normal modes**: Low-frequency collective motions via ProDy ANM
- **RMSIP**: Root Mean Square Inner Product measures mode overlap between antibodies
- **Collectivity**: Brüschweiler index quantifies how collective each mode is
- **Clustering**: Louvain algorithm identifies rigid vs. flexible antibody families

**Current status:**
This feature is **experimental**. The infrastructure computes and analyzes dynamics, but mode features are not yet integrated into the Generator/Critic models. See **Training Workflows → Option 2** for integration roadmap.

**Use cases (current):**
- Understand conformational diversity in the training set
- Identify rigid vs. flexible antibody families
- Exploratory analysis of CDR-H3 dynamics

**Use cases (after integration):**
- Condition generation on specific dynamics (flexible vs. rigid)
- Filter candidates by dynamical properties
- Generate antibodies matching target dynamics profile

**Dependencies:**
```bash
pip install -e ".[dynamics]"
```

## Testing

```bash
pytest
```

Run CDR-specific tests:
```bash
pytest tests/test_cdr.py -v
```

## License

MIT
