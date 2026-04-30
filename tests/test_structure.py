"""Tests for gantibody.data.structure."""

from __future__ import annotations

import numpy as np
import pytest

from gantigen.data.structure import (
    STRUCTURAL_DIM,
    ca_distance_matrix,
    extract_ca_coords,
    extract_sequence,
    parse_structure,
    structural_features,
)


class TestParseAndExtract:
    def test_parse_pdb(self, mini_pdb_file):
        structure = parse_structure(mini_pdb_file)
        assert structure is not None

    def test_extract_ca_coords_shape(self, mini_pdb_file):
        structure = parse_structure(mini_pdb_file)
        coords = extract_ca_coords(structure, "A")
        assert coords.shape == (5, 3)
        assert coords.dtype == np.float32

    def test_extract_sequence(self, mini_pdb_file):
        structure = parse_structure(mini_pdb_file)
        seq = extract_sequence(structure, "A")
        assert seq == "AGVLI"

    def test_missing_chain_raises(self, mini_pdb_file):
        structure = parse_structure(mini_pdb_file)
        with pytest.raises(KeyError):
            extract_ca_coords(structure, "Z")


class TestDistanceMatrix:
    def test_shape_and_symmetry(self):
        coords = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
        )
        dm = ca_distance_matrix(coords)
        assert dm.shape == (4, 4)
        np.testing.assert_array_almost_equal(dm, dm.T)
        np.testing.assert_array_almost_equal(np.diag(dm), 0.0)

    def test_known_distances(self):
        coords = np.array([[0, 0, 0], [3, 4, 0]], dtype=np.float32)
        dm = ca_distance_matrix(coords)
        np.testing.assert_almost_equal(dm[0, 1], 5.0)

    def test_single_residue(self):
        coords = np.array([[1, 2, 3]], dtype=np.float32)
        dm = ca_distance_matrix(coords)
        assert dm.shape == (1, 1)
        assert dm[0, 0] == 0.0


class TestStructuralFeatures:
    def test_output_dim(self, mini_pdb_file):
        structure = parse_structure(mini_pdb_file)
        coords = extract_ca_coords(structure, "A")
        feats = structural_features(coords)
        assert feats.shape == (STRUCTURAL_DIM,)
        assert feats.dtype == np.float32

    def test_deterministic(self, mini_pdb_file):
        structure = parse_structure(mini_pdb_file)
        coords = extract_ca_coords(structure, "A")
        f1 = structural_features(coords)
        f2 = structural_features(coords)
        np.testing.assert_array_equal(f1, f2)

    def test_small_chain_padded(self):
        """A chain with fewer residues than N_EIGENVALUES should be zero-padded."""
        coords = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
        feats = structural_features(coords)
        assert feats.shape == (STRUCTURAL_DIM,)
