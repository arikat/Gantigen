"""Tests for gantibody.embeddings.amplify (with mocked model)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from gantigen.embeddings.amplify import EMBEDDING_DIM


def _make_mock_model():
    """Return mock model + tokenizer that produce deterministic embeddings."""
    model = MagicMock()
    tokenizer = MagicMock()

    def fake_tokenize(seq, **kwargs):
        seq_len = len(seq) + 2
        return {
            "input_ids": torch.zeros(1, seq_len, dtype=torch.long),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        }

    def fake_tokenize_batch(seqs, **kwargs):
        max_len = max(len(s) for s in seqs) + 2
        batch = len(seqs)
        return {
            "input_ids": torch.zeros(batch, max_len, dtype=torch.long),
            "attention_mask": torch.ones(batch, max_len, dtype=torch.long),
        }

    tokenizer.side_effect = lambda *args, **kwargs: (
        fake_tokenize_batch(args[0], **kwargs)
        if isinstance(args[0], list)
        else fake_tokenize(args[0], **kwargs)
    )

    output = MagicMock()
    output.last_hidden_state = torch.randn(1, 12, EMBEDDING_DIM)
    model.return_value = output
    model.eval = MagicMock(return_value=model)
    model.to = MagicMock(return_value=model)

    return model, tokenizer


@pytest.fixture()
def mock_transformers():
    """Patch the transformers module so AMPLIFYEmbedder can be instantiated."""
    model, tokenizer = _make_mock_model()
    mock_mod = MagicMock()
    mock_mod.AutoModel.from_pretrained.return_value = model
    mock_mod.AutoTokenizer.from_pretrained.return_value = tokenizer
    with patch.dict(sys.modules, {"transformers": mock_mod}):
        yield model, tokenizer, mock_mod


class TestAMPLIFYEmbedder:
    def test_embed_returns_correct_shape(self, mock_transformers):
        from gantigen.embeddings.amplify import AMPLIFYEmbedder

        embedder = AMPLIFYEmbedder(device="cpu")
        emb = embedder.embed("ACDEFGHIKLMNPQRSTVWY")
        assert emb.shape == (EMBEDDING_DIM,)
        assert emb.dtype.name == "float32"

    def test_caching(self, mock_transformers):
        model, _, _ = mock_transformers
        from gantigen.embeddings.amplify import AMPLIFYEmbedder

        embedder = AMPLIFYEmbedder(device="cpu")
        emb1 = embedder.embed("ACDE")
        emb2 = embedder.embed("ACDE")
        np.testing.assert_array_equal(emb1, emb2)
        assert model.call_count == 1

    def test_embed_batch(self, mock_transformers):
        model, _, _ = mock_transformers
        # seq_len = max(4,4) + 2 special tokens = 6
        output = MagicMock()
        output.last_hidden_state = torch.randn(2, 6, EMBEDDING_DIM)
        model.return_value = output

        from gantigen.embeddings.amplify import AMPLIFYEmbedder

        embedder = AMPLIFYEmbedder(device="cpu")
        results = embedder.embed_batch(["ACDE", "FGHI"], batch_size=2, show_progress=False)
        assert len(results) == 2
        assert results[0].shape == (EMBEDDING_DIM,)

    def test_save_and_load_cache(self, mock_transformers, tmp_path):
        from gantigen.embeddings.amplify import AMPLIFYEmbedder

        cache_path = tmp_path / "cache.h5"
        embedder = AMPLIFYEmbedder(device="cpu", cache_path=cache_path)
        emb = embedder.embed("MNPQ")
        embedder.save_cache()
        assert cache_path.exists()

        embedder2 = AMPLIFYEmbedder(device="cpu", cache_path=cache_path)
        assert "MNPQ" in embedder2._cache
        np.testing.assert_array_equal(embedder2._cache["MNPQ"], emb)
