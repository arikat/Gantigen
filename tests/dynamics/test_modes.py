"""Tests for normal mode computation."""

import pytest
import numpy as np


def test_compute_modes_simple_chain():
    """Test mode computation on a simple linear chain."""
    pytest.importorskip("prody")
    from gantigen.dynamics.modes import compute_antibody_modes

    # Create a simple linear chain of 10 residues
    coords = np.array([[i, 0, 0] for i in range(10)], dtype=np.float32)

    eigvecs, eigvals, coll = compute_antibody_modes(coords, n_modes=5)

    # Check shapes
    assert eigvecs.shape == (30, 5)  # 3*10 atoms, 5 modes
    assert eigvals.shape == (5,)
    assert coll.shape == (5,)

    # Check eigenvalues are positive
    assert np.all(eigvals > 0)

    # Check collectivity is in [0, 1]
    assert np.all((coll >= 0) & (coll <= 1))


def test_modes_orthonormal():
    """Test that computed modes are orthonormal."""
    pytest.importorskip("prody")
    from gantigen.dynamics.modes import compute_antibody_modes

    coords = np.random.randn(15, 3).astype(np.float32)
    eigvecs, eigvals, coll = compute_antibody_modes(coords, n_modes=10)

    # Modes should be orthonormal
    inner_prod = np.dot(eigvecs.T, eigvecs)
    np.testing.assert_array_almost_equal(inner_prod, np.eye(10), decimal=5)


def test_extract_cdr_h3_coords_no_structure():
    """Test CDR-H3 extraction handles missing structure gracefully."""
    from gantigen.dynamics.modes import extract_cdr_h3_coords

    # Mock a simple structure that will fail
    class MockStructure:
        def __getitem__(self, idx):
            raise KeyError("Model not found")

    coords, imgt_pos, struct_idx = extract_cdr_h3_coords(
        structure=MockStructure(),
        chain_id="H",
        ab_sequence="QVQLQQSGAELARPGASVKL",  # Too short
        model_idx=0
    )

    assert coords is None
    assert imgt_pos is None
    assert struct_idx is None
