"""Tests for the inference / generation pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from gantigen.data.dataset import REPR_DIM, build_dataset_h5
from gantigen.data.structure import STRUCTURAL_DIM
from gantigen.embeddings.amplify import EMBEDDING_DIM
from gantigen.models.generator import Generator
from gantigen.models.discriminator import Critic


NOISE_DIM = 16
N_SAMPLES = 10


@pytest.fixture()
def trained_checkpoint(tmp_path) -> Path:
    """Save a tiny untrained model as a checkpoint."""
    gen = Generator(noise_dim=NOISE_DIM, condition_dim=REPR_DIM, output_dim=REPR_DIM, hidden_dim=64)
    crit = Critic(input_dim=REPR_DIM, condition_dim=REPR_DIM, hidden_dim=64)
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "generator_state": gen.state_dict(),
            "critic_state": crit.state_dict(),
        },
        ckpt_path,
    )
    return ckpt_path


@pytest.fixture()
def dummy_dataset_h5(tmp_path) -> Path:
    """Create a small HDF5 dataset for testing."""
    n = 5
    rng = np.random.default_rng(99)
    return build_dataset_h5(
        antibody_embeddings=rng.standard_normal((n, EMBEDDING_DIM)).astype(np.float32),
        antibody_structures=rng.standard_normal((n, STRUCTURAL_DIM)).astype(np.float32),
        antigen_embeddings=rng.standard_normal((n, EMBEDDING_DIM)).astype(np.float32),
        antigen_structures=rng.standard_normal((n, STRUCTURAL_DIM)).astype(np.float32),
        antibody_sequences=[f"ABSEQ{i}" for i in range(n)],
        antigen_sequences=[f"AGSEQ{i}" for i in range(n)],
        pdb_ids=[f"pdb{i}" for i in range(n)],
        output_path=tmp_path / "dataset.h5",
    )


def _make_mock_faiss(n_db: int, dim: int):
    """Create a mock faiss module that returns plausible NN results."""
    mock_faiss = MagicMock()
    mock_faiss.normalize_L2 = MagicMock()  # no-op

    mock_index = MagicMock()

    def _search(query, k):
        nq = query.shape[0]
        indices = np.random.randint(0, n_db, size=(nq, k)).astype(np.int64)
        similarities = np.random.rand(nq, k).astype(np.float32)
        return similarities, indices

    mock_index.search = _search
    mock_faiss.IndexFlatIP.return_value = mock_index
    return mock_faiss


class TestAntibodyGenerator:
    def test_generate_returns_dataframe(self, trained_checkpoint, dummy_dataset_h5):
        mock_faiss = _make_mock_faiss(n_db=5, dim=REPR_DIM)
        with patch.dict("sys.modules", {"faiss": mock_faiss}):
            from gantigen.generate import AntibodyGenerator

            gen = AntibodyGenerator(
                checkpoint_path=trained_checkpoint,
                dataset_h5_path=dummy_dataset_h5,
                device="cpu",
                noise_dim=NOISE_DIM,
                hidden_dim=64,
            )
            cond = np.random.default_rng(0).standard_normal(REPR_DIM).astype(np.float32)
            df = gen.generate(cond, n=N_SAMPLES)

        assert isinstance(df, pd.DataFrame)
        assert "rank" in df.columns
        assert "sequence_heavy" in df.columns
        assert "critic_score" in df.columns
        assert "similarity" in df.columns
        assert len(df) > 0
        assert list(df["rank"]) == list(range(1, len(df) + 1))

    def test_scores_are_sorted(self, trained_checkpoint, dummy_dataset_h5):
        mock_faiss = _make_mock_faiss(n_db=5, dim=REPR_DIM)
        with patch.dict("sys.modules", {"faiss": mock_faiss}):
            from gantigen.generate import AntibodyGenerator

            gen = AntibodyGenerator(
                checkpoint_path=trained_checkpoint,
                dataset_h5_path=dummy_dataset_h5,
                device="cpu",
                noise_dim=NOISE_DIM,
                hidden_dim=64,
            )
            cond = np.random.default_rng(1).standard_normal(REPR_DIM).astype(np.float32)
            df = gen.generate(cond, n=N_SAMPLES)

        scores = df["critic_score"].values
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


class TestEncodeAntigen:
    def test_output_shape(self):
        from gantigen.generate import encode_antigen

        embedder = MagicMock()
        embedder.embed.return_value = np.zeros(EMBEDDING_DIM, dtype=np.float32)

        result = encode_antigen("ACDE", embedder)
        assert result.shape == (REPR_DIM,)
        assert result.dtype == np.float32

    def test_with_structural_features(self):
        from gantigen.generate import encode_antigen

        embedder = MagicMock()
        embedder.embed.return_value = np.ones(EMBEDDING_DIM, dtype=np.float32)
        sf = np.ones(STRUCTURAL_DIM, dtype=np.float32) * 2.0

        result = encode_antigen("ACDE", embedder, structural_features=sf)
        assert result.shape == (REPR_DIM,)
        assert result[:EMBEDDING_DIM].sum() == EMBEDDING_DIM
        assert result[EMBEDDING_DIM:].sum() == pytest.approx(STRUCTURAL_DIM * 2.0)
