# gantigen: Methods and Algorithm Design

## Overview

gantigen is a structure-aware conditional generative model for *de novo* antibody
sequence design.  Given a target antigen protein sequence, it produces a ranked list of
candidate antibody heavy-chain sequences likely to bind that antigen.

The core idea is to combine **sequence information** (via a protein language model) with
**structural information** (via Cα distance-matrix spectral features) into a unified
representation, and then train a **Conditional Wasserstein GAN with Gradient Penalty
(CWGAN-GP)** to generate new antibody representations conditioned on antigen
representations.  Generated representations are decoded back to sequences through nearest-neighbor lookup against a reference library of known antibodies.

---

## 1. Data Acquisition

### 1.1 Source: The Structural Antibody Database (SAbDab)

Training data comes from [SAbDab](https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/summary/all/),
a curated database of all antibody structures deposited in the PDB.  SAbDab provides a
summary table that annotates each antibody structure with:

- PDB identifier
- Heavy/light chain IDs
- Antigen chain ID(s)
- Antigen type (protein, peptide, nucleic acid, etc.)

We filter for **protein antigens only**, yielding ~11,000 antibody–antigen complex
entries from ~4,000 unique PDB structures.

### 1.2 Structure Downloads

For each unique PDB ID, we download the corresponding **mmCIF file** from
[RCSB PDB](https://www.rcsb.org/).  Structures are stored locally and indexed in a
SQLite database that maps each SAbDab entry to its downloaded file, chain identifiers,
and metadata.

### 1.3 Handling of Multi-Pair Structures

Many PDB deposits contain multiple antibody–antigen pairs within the same structure.
SAbDab enumerates each antibody heavy-chain / antigen-chain pairing as a separate row,
so a single PDB can contribute multiple training examples.  We process every pairing
independently: the same CIF file is parsed once, but coordinates and sequences are
extracted for each specific chain combination.

**NMR ensembles** are a notable case.  NMR structures typically deposit 10–20
conformational models, each representing a backbone conformation consistent with the
experimental restraints.  SAbDab lists each model × chain pairing separately (e.g., a
structure with 10 models and 4 unique Ab–Ag pairings yields 40 entries).  We retain all
of them.  Because the amino-acid sequence is identical across models, the **960-dim
AMPLIFY sequence embedding is the same** for every model of a given chain.  However, the
**70-dim structural features vary** across models—eigenvalues, contact fractions, and
radius of gyration shift with each conformational snapshot.  This means the final
1030-dim representation differs only in its structural component, effectively providing
the GAN with multiple conformational views of the same sequence.  This acts as a natural
form of data augmentation that reflects genuine structural flexibility, which is
particularly relevant for antibody CDR loops (especially CDR-H3) where backbone dynamics
are biologically significant.

---

## 2. Representation: Combining Sequence and Structure

A central design choice is that every protein chain (antibody or antigen) is represented
as a **fixed-length 1030-dimensional vector** that encodes both sequence-level semantics
and 3D structural properties.

### 2.1 Sequence Embeddings (960 dimensions)

We use [AMPLIFY](https://huggingface.co/chandar-lab/AMPLIFY_350M) (Antibody-aware
Masked Protein Language model with Integrated Fine-tuning), a 350M-parameter protein
language model from Mila / Chandar Lab.  AMPLIFY is pretrained on large-scale protein
sequence databases and produces per-residue contextualized embeddings.

For each chain:

1. Tokenize the amino-acid sequence using AMPLIFY's tokenizer.
2. Run a forward pass (with `output_hidden_states=True`).
3. Take the output of the **last transformer layer** (before the masked LM decoder head)
   to obtain per-residue hidden states of dimension 960.
4. Strip the special `[CLS]` and `[SEP]` tokens.
5. **Mean-pool** over residue positions to produce a single 960-dimensional sequence
   embedding.

Embeddings are cached to HDF5 on disk to avoid redundant computation across runs.

### 2.2 Structural Features (70 dimensions)

To capture 3D fold information, we extract a fixed-size structural feature vector from
each chain's atomic coordinates:

**Step 1 — Cα Distance Matrix.**
From the mmCIF file, we extract the Cα (alpha-carbon) coordinates for every standard
amino acid residue in the chain.  We compute the full *N* × *N* pairwise Euclidean
distance matrix, where *N* is the number of residues.  This matrix is a rotation- and
translation-invariant description of the protein's 3D structure.

**Step 2 — Spectral Compression.**
Because *N* varies across chains, we cannot feed the raw distance matrix into a
fixed-architecture neural network.  Instead, we compute the **eigenvalue spectrum** of
the distance matrix: the top-64 eigenvalues (sorted by magnitude, zero-padded if
*N* < 64).  This is analogous to a spectral graph embedding—the eigenvalues capture the
dominant geometric modes of the structure (overall elongation, branching, compactness).

**Step 3 — Contact Map Statistics.**
We compute the fraction of residue pairs whose Cα–Cα distance falls below three
thresholds (8 Å, 12 Å, 15 Å).  These contact fractions summarize how tightly packed
the fold is at different spatial scales:

- **8 Å** captures direct residue–residue contacts (e.g., hydrogen bonds, salt bridges).
- **12 Å** captures medium-range packing.
- **15 Å** captures the broader fold topology.

**Step 4 — Global Statistics.**
Three scalar features provide an overall size/shape summary:

- **Radius of gyration**: root-mean-square distance of all Cα atoms from the centroid.
  Measures how compact or extended the structure is.
- **Mean pairwise distance**: average over all upper-triangle entries.
- **Standard deviation of pairwise distances**: measures structural heterogeneity.

The concatenation of [64 eigenvalues | 3 contact fractions | 3 global stats] yields a
**70-dimensional structural feature vector** per chain.

### 2.3 Unified Representation

The final representation for any protein chain is the concatenation:

```
r = [AMPLIFY_embedding (960-dim) | structural_features (70-dim)]  →  1030 dimensions
```

Both the antibody and antigen in each training pair are represented this way, giving the
GAN a rich, multimodal view of each protein.

---

## 3. Generative Model: Conditional WGAN-GP

### 3.1 Why a Wasserstein GAN?

Standard GANs optimize a Jensen–Shannon divergence objective that is known to suffer from
mode collapse and training instability.  The Wasserstein GAN (WGAN) instead minimizes the
**Earth Mover's (Wasserstein-1) distance** between the real and generated distributions.
This provides:

- Smoother, more meaningful gradients for the generator (even when the critic is
  near-optimal).
- A loss metric (the Wasserstein distance estimate) that correlates with sample quality,
  making training easier to monitor.

The **gradient penalty** (GP) variant replaces weight clipping with a soft constraint on
the critic's Lipschitz constant, computed by penalizing the norm of the critic's gradient
along interpolations between real and generated samples:

```
GP = E[(‖∇_x̂ D(x̂, c)‖₂ − 1)²]
```

where x̂ = α·x_real + (1−α)·x_fake and α ~ Uniform(0,1).

### 3.2 Conditioning Mechanism

The GAN is **conditional**: both the generator and critic receive the antigen
representation as an auxiliary input.  This allows the model to learn the
antigen-specific distribution of antibodies:

- **Generator**: takes a noise vector *z* ~ N(0, I) of dimension 128 concatenated with
  the antigen condition vector (1030-dim), and outputs a synthetic antibody
  representation (1030-dim).
- **Critic**: takes an antibody representation concatenated with the antigen condition
  and outputs a scalar score estimating how "real" the antibody is for that antigen.

The conditioning means the model does not just learn the marginal distribution of
antibodies—it learns the **conditional distribution of antibodies given a specific
antigen**, which is the biologically relevant quantity.

### 3.3 Network Architecture

Both networks are fully-connected feedforward architectures:

**Generator** (noise_dim + 1030 → 1030):
- 3 hidden layers of 1024 units each
- LayerNorm + LeakyReLU(0.2) after each hidden layer
- Linear output (no final activation, since representations are real-valued)

**Critic** (1030 + 1030 → 1):
- 3 hidden layers with reducing width: 1024 → 512 → 256
- LayerNorm + LeakyReLU(0.2) after each hidden layer
- Scalar linear output (no sigmoid—this is a Wasserstein critic, not a classifier)

### 3.4 Training Procedure

Following the WGAN-GP protocol:

1. **Critic updates**: for each generator update, train the critic for *n_critic* = 5
   steps.  Each step minimizes:

   ```
   L_C = E[D(G(z, c), c)] − E[D(x_real, c)] + λ · GP
   ```

   where λ = 10 (gradient penalty coefficient).

2. **Generator update**: minimize:

   ```
   L_G = −E[D(G(z, c), c)]
   ```

   i.e., the generator tries to maximize the critic's score on its fake samples.

3. **Optimizer**: Adam with lr = 1e-4 and β = (0.5, 0.9), as recommended for WGAN-GP.

4. **Checkpoints** are saved every 10 epochs and at the end of training.

---

## 4. Inference and Sequence Decoding

### 4.1 Antigen Encoding

At inference time, the user provides a target antigen amino-acid sequence.  We compute
its AMPLIFY embedding (960-dim).  If no structure is available for the antigen, structural
features are zero-filled—the model can still generate using sequence information alone.

### 4.2 Candidate Generation

The generator produces *n* (default 100) candidate antibody representations by sampling
*n* independent noise vectors and passing them through the generator conditioned on the
antigen representation.

### 4.3 Scoring

Each generated representation is scored by the critic (also conditioned on the antigen).
The critic score serves as a proxy for quality—higher-scored candidates are those the
critic judges as most similar to real antibodies for the given antigen.

### 4.4 Nearest-Neighbor Decoding

The generator operates in embedding space, not sequence space.  To recover actual
amino-acid sequences, we use **FAISS** (Facebook AI Similarity Search) to find the
nearest known antibody in the training set for each generated representation:

1. Build a FAISS index over all training antibody representations (L2-normalized,
   indexed with inner product for cosine similarity).
2. For each generated representation, query the index for the closest match.
3. Return the amino-acid sequence of that nearest neighbor.

This nearest-neighbor approach guarantees that every output is a valid, naturally-
occurring antibody sequence.  The diversity comes from the generator exploring different
regions of embedding space, which map to different known antibodies.

### 4.5 Naturalness Scoring

Because the GAN generates in embedding space and decodes via nearest-neighbor lookup,
every output sequence is drawn from the known antibody library.  However, different
candidates may land on sequences that are more or less representative of the broader
natural antibody repertoire.  To quantify this, we compute a **naturalness score** for
each candidate by comparing it against the full deduplicated library of training antibody
sequences.

For each candidate heavy-chain sequence *s*:

1. **Sequence identity** is computed against every unique antibody in the reference
   library using a positional alignment: the fraction of matching residues at each
   position, normalized by the length of the longer sequence (so length mismatches are
   penalized).

2. **Naturalness** (`naturalness`): the maximum sequence identity to any reference
   antibody.  A score of 1.0 means the candidate is identical to a known antibody; lower
   values indicate the candidate diverges from the closest known sequence.

3. **Top-5 mean naturalness** (`naturalness_top5_mean`): the average sequence identity to
   the 5 most similar reference antibodies.  This captures whether the candidate sits in a
   dense, well-populated region of sequence space (high mean) or is an outlier with only
   one close neighbor (high max but low mean).

4. **Nearest natural PDB** (`nearest_natural_pdb`): the PDB ID of the most similar
   reference antibody, providing a direct structural comparator for experimental follow-up.

These scores provide a complementary axis to the critic score.  A candidate with a high
critic score but low naturalness may be an unusual sequence the GAN is confident about—
worth investigating but potentially risky for developability.  A candidate with both high
critic score and high naturalness is the safest bet: the GAN considers it realistic *and*
it closely resembles well-characterized antibodies.

### 4.6 Output Ranking

Candidates are sorted by descending critic score, deduplicated (if multiple noise samples
map to the same nearest neighbor), and written to a CSV file with columns:

| Column | Description |
|---|---|
| `rank` | Position in the ranked list |
| `sequence_heavy` | Heavy-chain amino-acid sequence |
| `pdb_source` | PDB ID of the nearest-neighbor antibody (embedding-space match) |
| `critic_score` | WGAN critic score (higher = more realistic for this antigen) |
| `similarity` | Cosine similarity to the generated representation |
| `naturalness` | Max sequence identity to any known antibody (0–1) |
| `naturalness_top5_mean` | Mean sequence identity to 5 most similar known antibodies |
| `nearest_natural_pdb` | PDB ID of the most sequence-similar known antibody |

The `critic_score` and `naturalness` columns provide two independent quality axes that
can be combined or filtered according to the user's risk tolerance.

---

## 5. Pipeline Summary

```
                ┌─────────────────────┐
                │    SAbDab + RCSB     │
                │  (antibody–antigen   │
                │   complex structures)│
                └──────────┬──────────┘
                           │
                    download & index
                           │
                ┌──────────▼──────────┐
                │   For each complex:  │
                │  ┌────────────────┐  │
                │  │  AMPLIFY embed  │──┤── 960-dim sequence embedding
                │  └────────────────┘  │
                │  ┌────────────────┐  │
                │  │  Cα dist matrix │  │
                │  │  → eigenvalues  │──┤── 70-dim structural features
                │  │  → contacts     │  │
                │  │  → global stats │  │
                │  └────────────────┘  │
                └──────────┬──────────┘
                           │
                    concatenate → 1030-dim
                           │
                ┌──────────▼──────────┐
                │   CWGAN-GP Training  │
                │                      │
                │  G(z, antigen) → ab  │
                │  D(ab, antigen) → ℝ  │
                └──────────┬──────────┘
                           │
                ┌──────────▼──────────┐
                │     Inference        │
                │                      │
                │  antigen → AMPLIFY   │
                │  → G(z, cond) × n    │
                │  → score by D        │
                │  → NN decode (FAISS) │
                │  → ranked CSV        │
                └─────────────────────┘
```

---

## 6. Design Rationale and Limitations

### Why full heavy-chain generation instead of CDR-focused design?

Most recent computational antibody design tools (DiffAb, MEAN/dyMEAN, AbDiffuser) focus
on generating only the CDR loops—particularly CDR-H3—while grafting them onto conserved
germline frameworks.  The rationale is sound: CDRs are the primary determinant of binding
specificity, and framework regions are highly conserved (~80–90% identity across
germlines), so concentrating generative capacity on CDRs reduces the search space from
~120 residues to ~30.

gantigen takes a full heavy-chain approach instead.  This is a deliberate choice with
biological motivation:

**Allosteric and long-range effects.**  There is growing evidence that framework residues
influence binding beyond simple scaffolding.  Vernier zone residues—positions structurally
adjacent to CDRs but formally outside them—directly modulate CDR-H3 loop conformation and
rigidity.  Studies of affinity maturation have shown that reverting somatic hypermutation
changes in the framework can reduce binding affinity even with identical CDR sequences,
implying that framework and CDR regions co-evolve during the immune response.  Mutations
at the VH/VL interface can alter the relative domain orientation, indirectly reshaping the
paratope geometry.  A CDR-only model cannot capture these effects.

**Fab glycosylation.**  N-linked glycosylation sites (N-X-S/T motifs) can be introduced
anywhere in the variable region through somatic hypermutation and occur in ~15–25% of
serum IgGs.  When present near or within CDR loops, glycans can directly participate in
antigen recognition; when present in the framework, they can alter CDR loop flexibility
and presentation.  Framework glycosylation sites are invisible to CDR-only models.

**Embedding-space generation amortizes the cost.**  Because gantigen operates in the
1030-dim representation space (not residue-by-residue), the model does not explicitly
"spend" generative capacity on each framework position.  The AMPLIFY embedding is
produced by a transformer with full self-attention over the entire sequence, so framework
context is already integrated into the CDR-region dimensions of the embedding.  In
practice, the GAN learns that framework-related dimensions have low variance and
naturally allocates its capacity toward the higher-variance CDR-driven components—achieving
a soft version of CDR focus without discarding framework information.

### Why combine sequence and structure?

Protein function is determined by 3D structure, but large-scale protein language models
are trained on sequence alone.  By explicitly incorporating distance-matrix-derived
structural features, we give the GAN access to fold-level information that the language
model may not fully capture—particularly the spatial arrangement of residues in the
binding interface.

### Why spectral features instead of the raw distance matrix?

Distance matrices vary in size with chain length and contain O(N²) values.  The spectral
decomposition provides a principled, size-invariant compression: eigenvalues capture the
dominant geometric modes regardless of protein length.  Combined with contact fractions
and global statistics, 70 dimensions suffice to discriminate major fold families.

### Why nearest-neighbor decoding instead of direct sequence generation?

Generating valid protein sequences autoregressively or by discrete sampling from a
continuous embedding is an open and difficult problem.  Nearest-neighbor decoding sidesteps
this entirely: it guarantees valid, natural sequences and is trivial to implement with
FAISS.  The tradeoff is that output diversity is limited to the training library.  Future
work could replace this with a learned decoder (e.g., a conditional protein language model
fine-tuned to "invert" the embedding).

### Known limitations

- **Diversity ceiling**: Output sequences are restricted to the ~11,000 antibodies in
  SAbDab.  The model cannot produce truly novel sequences, only novel *selections* from
  the library conditioned on a new antigen.
- **Heavy chain only**: The current pipeline models the heavy chain.  Extending to
  heavy + light chain pairs is straightforward but doubles the representation size.
- **No binding affinity modeling**: The critic score is a distributional realism metric,
  not a binding affinity predictor.  High critic score means "this looks like a real
  antibody for this antigen class," not "this binds tightly."
- **Structural features require a solved structure**: If only a sequence is available for
  the antigen (no PDB structure), structural features are zero-filled.  Predicted
  structures (e.g., from AlphaFold) could be substituted.

---

## References

- Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein Generative Adversarial
  Networks. *ICML*.
- Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017).
  Improved Training of Wasserstein GANs. *NeurIPS*.
- Dunbar, J., et al. (2014). SAbDab: the Structural Antibody Database. *Nucleic Acids
  Research*, 42(D1), D1140–D1146.
- Fournier, D., et al. (2024). AMPLIFY: A protein language model for antibody sequences.
  Mila / Chandar Lab.  [HuggingFace: chandar-lab/AMPLIFY_350M](https://huggingface.co/chandar-lab/AMPLIFY_350M)
- Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs.
  *IEEE Transactions on Big Data*.
