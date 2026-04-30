"""Tests for mode feature extraction."""

import pytest
import numpy as np


def test_extract_mode_features_shape():
    """Test that feature extraction returns correct shape."""
    from gantigen.dynamics.features import extract_mode_features

    eigvecs = np.random.randn(30, 10).astype(np.float32)
    eigvals = np.random.rand(10).astype(np.float32) + 0.1
    coll = np.random.rand(10).astype(np.float32)

    features = extract_mode_features(eigvecs, eigvals, coll, n_features=20)

    assert features.shape == (20,)
    assert features.dtype == np.float32


def test_extract_mode_features_deterministic():
    """Test that feature extraction is deterministic."""
    from gantigen.dynamics.features import extract_mode_features

    eigvecs = np.random.randn(30, 10).astype(np.float32)
    eigvals = np.random.rand(10).astype(np.float32) + 0.1
    coll = np.random.rand(10).astype(np.float32)

    features1 = extract_mode_features(eigvecs, eigvals, coll)
    features2 = extract_mode_features(eigvecs, eigvals, coll)

    np.testing.assert_array_equal(features1, features2)


def test_compute_flexibility():
    """Test flexibility computation."""
    from gantigen.dynamics.features import compute_flexibility

    # Higher eigenvalues = stiffer = lower flexibility
    stiff_eigvals = np.array([10.0, 8.0, 6.0], dtype=np.float32)
    flexible_eigvals = np.array([1.0, 0.8, 0.6], dtype=np.float32)

    stiff_flex = compute_flexibility(stiff_eigvals)
    flexible_flex = compute_flexibility(flexible_eigvals)

    # Flexible system should have higher flexibility
    assert flexible_flex > stiff_flex


def test_mode_overlap():
    """Test mode overlap computation."""
    from gantigen.dynamics.features import compute_mode_overlap

    # Create orthonormal modes
    modes_a, _ = np.linalg.qr(np.random.randn(30, 5).astype(np.float32))
    modes_b, _ = np.linalg.qr(np.random.randn(30, 5).astype(np.float32))

    overlap = compute_mode_overlap(modes_a, modes_b)

    assert overlap.shape == (5, 5)
    # Overlap values should be in [0, 1] for orthonormal modes (absolute value of inner products)
    assert np.all((overlap >= 0) & (overlap <= 1))
