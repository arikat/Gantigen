"""Inference pipeline: given an antigen sequence, generate ranked antibody candidates."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gantigen.data.dataset import AntibodyAntigenDataset, REPR_DIM
from gantigen.data.structure import STRUCTURAL_DIM
from gantigen.embeddings.amplify import EMBEDDING_DIM
from gantigen.models.generator import Generator
from gantigen.models.discriminator import Critic
from gantigen.utils import to_numpy

logger = logging.getLogger(__name__)


def _sequence_identity(seq_a: str, seq_b: str) -> float:
    """Compute normalized sequence identity between two sequences.

    Uses global alignment length (max of the two lengths) as the denominator
    so that identity is penalized for length mismatches.
    """
    min_len = min(len(seq_a), len(seq_b))
    max_len = max(len(seq_a), len(seq_b))
    if max_len == 0:
        return 0.0
    matches = sum(a == b for a, b in zip(seq_a[:min_len], seq_b[:min_len]))
    return matches / max_len


def _naturalness_scores(
    candidate_seq: str,
    reference_seqs: list[str],
    reference_pdbs: list[str],
    top_k: int = 5,
) -> dict[str, float | str]:
    """Score a candidate sequence against a library of known antibodies.

    Returns the max identity, mean identity of the top-k most similar
    sequences, and the PDB source of the closest match.
    """
    identities = [
        (_sequence_identity(candidate_seq, ref), i)
        for i, ref in enumerate(reference_seqs)
    ]
    identities.sort(key=lambda x: -x[0])

    best_id, best_idx = identities[0]
    top_k_ids = [v for v, _ in identities[: min(top_k, len(identities))]]

    return {
        "naturalness": best_id,
        "naturalness_top5_mean": sum(top_k_ids) / len(top_k_ids),
        "nearest_natural_pdb": reference_pdbs[best_idx],
        "nearest_natural_seq": reference_seqs[best_idx],
    }


class AntibodyGenerator:
    """End-to-end antibody generation given an antigen sequence."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        dataset_h5_path: str | Path,
        device: str | None = None,
        noise_dim: int = 128,
        hidden_dim: int = 1024,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.noise_dim = noise_dim

        # Load models
        self.generator = Generator(noise_dim=noise_dim, hidden_dim=hidden_dim)
        self.critic = Critic(hidden_dim=hidden_dim)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.generator.load_state_dict(ckpt["generator_state"])
        self.critic.load_state_dict(ckpt["critic_state"])
        self.generator.to(self.device).eval()
        self.critic.to(self.device).eval()

        # Load training dataset for NN decoding + naturalness reference
        self.dataset = AntibodyAntigenDataset(dataset_h5_path)
        self._build_faiss_index()
        self._build_reference_library()

    def _build_faiss_index(self) -> None:
        """Build a FAISS index over training antibody representations."""
        import faiss

        raw = self.dataset.all_antibody_reprs()
        reprs = np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(raw.shape).copy()
        faiss.normalize_L2(reprs)
        self._faiss = faiss
        self.index = faiss.IndexFlatIP(reprs.shape[1])
        self.index.add(reprs)
        logger.info("FAISS index built with %d vectors (dim=%d)", reprs.shape[0], reprs.shape[1])

    def _build_reference_library(self) -> None:
        """Deduplicate training antibody sequences for naturalness scoring."""
        seen: dict[str, str] = {}
        for i in range(len(self.dataset)):
            meta = self.dataset.get_metadata(i)
            seq = meta["antibody_seq"]
            if seq not in seen:
                seen[seq] = meta["pdb"]
        self._ref_seqs = list(seen.keys())
        self._ref_pdbs = list(seen.values())
        logger.info("Reference library: %d unique antibody sequences", len(self._ref_seqs))

    @torch.no_grad()
    def generate(
        self,
        antigen_condition: np.ndarray,
        n: int = 100,
        germline: str | None = None,
    ) -> pd.DataFrame:
        """Generate n antibody candidates and return a ranked DataFrame.

        Parameters
        ----------
        antigen_condition:
            1-D array of shape (REPR_DIM,) — the concatenated antigen embedding
            + structural features.  Use :func:`encode_antigen` to produce this.
        n:
            Number of candidates to generate.
        germline:
            If provided, extract CDRs from generated sequences and graft them
            onto the specified germline framework (e.g., 'IGHV1-69*01').
        """
        cond = torch.tensor(antigen_condition.tolist(), dtype=torch.float32).to(self.device)
        cond = cond.unsqueeze(0).expand(n, -1)

        z = torch.randn(n, self.noise_dim, device=self.device)
        fake_reprs = self.generator(z, cond)
        scores = self.critic(fake_reprs, cond).squeeze(-1)

        fake_np = to_numpy(fake_reprs)
        scores_np = to_numpy(scores)

        # NN lookup
        query = fake_np.copy()
        self._faiss.normalize_L2(query)
        similarities, indices = self.index.search(query, 1)
        similarities = similarities.squeeze(-1)
        indices = indices.squeeze(-1)

        rows = []
        for i in range(n):
            meta = self.dataset.get_metadata(int(indices[i]))
            seq = meta["antibody_seq"]

            # If germline is specified, extract CDRs and graft onto framework
            if germline:
                from gantigen.cdr import extract_cdrs
                from gantigen.germline import graft_cdrs_from_cdr_object

                cdrs = extract_cdrs(seq, scheme="imgt")
                if cdrs:
                    grafted = graft_cdrs_from_cdr_object(cdrs, germline_name=germline)
                    if grafted:
                        seq = grafted.full_sequence
                    else:
                        logger.warning(f"Failed to graft CDRs onto {germline} for candidate {i}")
                else:
                    logger.warning(f"Failed to extract CDRs from sequence for candidate {i}")

            nat = _naturalness_scores(
                seq, self._ref_seqs, self._ref_pdbs, top_k=5,
            )

            rows.append(
                {
                    "rank": 0,
                    "sequence_heavy": seq,
                    "sequence_light": "",
                    "pdb_source": meta["pdb"],
                    "critic_score": float(scores_np[i]),
                    "similarity": float(similarities[i]),
                    "naturalness": nat["naturalness"],
                    "naturalness_top5_mean": nat["naturalness_top5_mean"],
                    "nearest_natural_pdb": nat["nearest_natural_pdb"],
                }
            )

        df = pd.DataFrame(rows)
        df = df.sort_values("critic_score", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        df = df.drop_duplicates(subset=["sequence_heavy"], keep="first").reset_index(drop=True)
        df["rank"] = df.index + 1
        return df


def encode_antigen(
    sequence: str,
    embedder,
    structural_features: np.ndarray | None = None,
) -> np.ndarray:
    """Encode an antigen sequence into the condition vector for the generator.

    Parameters
    ----------
    sequence:
        Amino-acid sequence string.
    embedder:
        An ``AMPLIFYEmbedder`` instance.
    structural_features:
        Optional precomputed structural features.  If *None*, zeros are used.
    """
    emb = embedder.embed(sequence)
    if structural_features is None:
        structural_features = np.zeros(STRUCTURAL_DIM, dtype=np.float32)
    return np.concatenate([emb, structural_features]).astype(np.float32)
