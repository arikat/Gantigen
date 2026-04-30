"""Tests for RMSIP similarity computation."""

import pytest
import numpy as np


def test_rmsip_identical_modes():
    """RMSIP of identical mode sets should be 1.0."""
    from gantigen.dynamics.similarity import compute_rmsip

    # Create orthonormal modes using QR decomposition
    random_modes = np.random.randn(30, 10).astype(np.float32)
    modes, _ = np.linalg.qr(random_modes)
    rmsip = compute_rmsip(modes, modes)

    np.testing.assert_almost_equal(rmsip, 1.0, decimal=5)


def test_rmsip_orthogonal_modes():
    """RMSIP of orthogonal mode sets should be ~0.0."""
    from gantigen.dynamics.similarity import compute_rmsip

    # Create two orthogonal sets of modes
    modes_a = np.eye(30, dtype=np.float32)[:, :10]
    modes_b = np.eye(30, dtype=np.float32)[:, 10:20]

    rmsip = compute_rmsip(modes_a, modes_b)

    np.testing.assert_almost_equal(rmsip, 0.0, decimal=5)


def test_rmsip_symmetry():
    """RMSIP should be symmetric: RMSIP(A, B) = RMSIP(B, A)."""
    from gantigen.dynamics.similarity import compute_rmsip

    # Create orthonormal modes
    modes_a, _ = np.linalg.qr(np.random.randn(30, 10).astype(np.float32))
    modes_b, _ = np.linalg.qr(np.random.randn(30, 10).astype(np.float32))

    rmsip_ab = compute_rmsip(modes_a, modes_b)
    rmsip_ba = compute_rmsip(modes_b, modes_a)

    np.testing.assert_almost_equal(rmsip_ab, rmsip_ba, decimal=6)


def test_rmsip_range():
    """RMSIP should be in [0, 1]."""
    from gantigen.dynamics.similarity import compute_rmsip

    # Test with orthonormal random modes
    for _ in range(10):
        modes_a, _ = np.linalg.qr(np.random.randn(30, 10).astype(np.float32))
        modes_b, _ = np.linalg.qr(np.random.randn(30, 10).astype(np.float32))

        rmsip = compute_rmsip(modes_a, modes_b)

        assert 0.0 <= rmsip <= 1.0


def test_bhattacharyya_identical():
    """Bhattacharyya coefficient should be 1.0 for identical distributions."""
    from gantigen.dynamics.similarity import compute_bhattacharyya

    modes, _ = np.linalg.qr(np.random.randn(30, 10).astype(np.float32))
    eigvals = np.random.rand(10).astype(np.float32) + 0.1

    bc = compute_bhattacharyya(modes, eigvals, modes, eigvals)

    np.testing.assert_almost_equal(bc, 1.0, decimal=5)
