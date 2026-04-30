"""AMPLIFY protein language model wrapper for embedding extraction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from tqdm import tqdm

from gantigen.utils import to_numpy

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "chandar-lab/AMPLIFY_350M"
EMBEDDING_DIM = 960  # hidden size for AMPLIFY 350M


def _precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    """Replicates AMPLIFY's rotary.precompute_freqs_cis (standard LLaMA RoPE)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    return torch.polar(torch.ones_like(freqs), freqs)


def _fix_freqs_cis(model: torch.nn.Module, device: str) -> None:
    """Always recompute freqs_cis after loading.

    AMPLIFY stores freqs_cis as a plain tensor attribute (not a registered
    buffer), so ``from_pretrained`` may leave it on the meta device, with
    corrupt data, or with an unexpected dtype.  Unconditionally recomputing
    it is cheap and guarantees correctness.
    """
    if not hasattr(model, "freqs_cis"):
        return
    cfg = model.config
    dim = cfg.hidden_size // cfg.num_attention_heads
    old_device = model.freqs_cis.device
    model.freqs_cis = _precompute_freqs_cis(dim, cfg.max_length).to(device)
    logger.info(
        "Recomputed freqs_cis: shape=%s dtype=%s (was on %s)",
        model.freqs_cis.shape, model.freqs_cis.dtype, old_device,
    )


def _to_additive_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Convert a boolean/0-1 attention mask to the additive format AMPLIFY expects.

    AMPLIFY wants 0.0 for real tokens and -inf for padding tokens.
    """
    return torch.where(attention_mask.bool(), 0.0, float("-inf"))


class AMPLIFYEmbedder:
    """Wraps the AMPLIFY model for batch embedding extraction with disk caching."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        cache_path: str | Path | None = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading AMPLIFY model %s on %s", model_name, self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            device_map=None,
            low_cpu_mem_usage=False,
            torch_dtype=torch.float32,
        ).to(self.device)
        _fix_freqs_cis(self.model, self.device)
        self.model.eval()

        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, np.ndarray] = {}
        if self.cache_path and self.cache_path.exists():
            self._load_cache()

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def _load_cache(self) -> None:
        with h5py.File(self.cache_path, "r") as f:
            for key in f:
                self._cache[key] = f[key][:]
        logger.info("Loaded %d cached embeddings from %s", len(self._cache), self.cache_path)

    def save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(self.cache_path, "w") as f:
            for key, emb in self._cache.items():
                f.create_dataset(key, data=np.asarray(emb, dtype=np.float32))
        logger.info("Saved %d embeddings to %s", len(self._cache), self.cache_path)

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    @torch.no_grad()
    def embed(self, sequence: str) -> np.ndarray:
        """Return the mean-pooled embedding (EMBEDDING_DIM,) for a single sequence."""
        if sequence in self._cache:
            return self._cache[sequence]

        tokens = self.tokenizer(sequence, return_tensors="pt", padding=False)
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        if "attention_mask" in tokens:
            tokens["attention_mask"] = _to_additive_mask(tokens["attention_mask"])
        outputs = self.model(**tokens, output_hidden_states=True)

        hidden = outputs.hidden_states[-1][0]  # last layer, first (only) sample
        if hidden.shape[0] > 2:
            hidden = hidden[1:-1]
        embedding = to_numpy(hidden.mean(dim=0))

        self._cache[sequence] = embedding
        return embedding

    @staticmethod
    def _effective_batch_size(max_seq_len: int, requested: int) -> int:
        """Reduce batch size for long sequences to avoid OOM."""
        if max_seq_len > 1000:
            return 1
        if max_seq_len > 500:
            return min(requested, 2)
        if max_seq_len > 250:
            return min(requested, 4)
        return requested

    def embed_batch(
        self,
        sequences: Sequence[str],
        batch_size: int = 16,
        show_progress: bool = True,
    ) -> list[np.ndarray]:
        """Embed multiple sequences, using cache where possible.

        Sequences are sorted by length before batching to minimize padding
        waste and memory usage.  Batch size is dynamically reduced for long
        sequences to prevent OOM.
        """
        results: list[np.ndarray | None] = [None] * len(sequences)
        to_compute: list[tuple[int, str]] = []

        for i, seq in enumerate(sequences):
            if seq in self._cache:
                results[i] = self._cache[seq]
            else:
                to_compute.append((i, seq))

        # Sort by length so similar-length sequences are batched together,
        # minimizing padding and keeping memory usage predictable.
        to_compute.sort(key=lambda x: len(x[1]))

        total_batches = 0
        pos = 0
        while pos < len(to_compute):
            max_len = len(to_compute[min(pos + batch_size - 1, len(to_compute) - 1)][1])
            bs = self._effective_batch_size(max_len, batch_size)
            pos += bs
            total_batches += 1

        pos = 0
        pbar = tqdm(total=total_batches, desc="AMPLIFY embeddings", disable=not (show_progress and to_compute))

        while pos < len(to_compute):
            # Peek at the longest sequence in the upcoming window to set batch size
            window_end = min(pos + batch_size, len(to_compute))
            max_len = len(to_compute[window_end - 1][1])
            bs = self._effective_batch_size(max_len, batch_size)

            batch = to_compute[pos : pos + bs]
            pos += bs
            batch_seqs = [seq for _, seq in batch]

            tokens = self.tokenizer(
                batch_seqs, return_tensors="pt", padding=True, truncation=True
            )
            tokens = {k: v.to(self.device) for k, v in tokens.items()}

            bool_mask = tokens["attention_mask"].clone() if "attention_mask" in tokens else None
            if "attention_mask" in tokens:
                tokens["attention_mask"] = _to_additive_mask(tokens["attention_mask"])

            with torch.no_grad():
                outputs = self.model(**tokens, output_hidden_states=True)

            hidden_states = outputs.hidden_states[-1]  # (B, L, D)

            for j, (idx, seq) in enumerate(batch):
                h = hidden_states[j]
                if bool_mask is not None:
                    m = bool_mask[j]
                else:
                    m = torch.ones(h.shape[0])
                if h.shape[0] > 2:
                    h = h[1:-1]
                    m = m[1:-1]
                m = m.unsqueeze(-1).float()
                emb = (h * m).sum(dim=0) / m.sum().clamp(min=1)
                emb_np = to_numpy(emb)
                self._cache[seq] = emb_np
                results[idx] = emb_np

            pbar.update(1)

        pbar.close()
        return results  # type: ignore[return-value]
