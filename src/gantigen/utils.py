"""Shared utilities."""

from __future__ import annotations

import numpy as np
import torch


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Safely convert a torch tensor to a C-contiguous float32 numpy array.

    Works around dtype interop issues between torch 2.2 and numpy 2.0.
    """
    raw = tensor.cpu().detach().float().numpy()
    return np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(raw.shape).copy()
