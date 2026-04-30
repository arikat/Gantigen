"""Shared fixtures for gantibody tests."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pytest

from gantigen.data.structure import STRUCTURAL_DIM
from gantigen.embeddings.amplify import EMBEDDING_DIM
from gantigen.data.dataset import REPR_DIM


@pytest.fixture()
def tmp_data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    return d


@pytest.fixture()
def dummy_ab_embedding() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.standard_normal(EMBEDDING_DIM).astype(np.float32)


@pytest.fixture()
def dummy_ag_embedding() -> np.ndarray:
    rng = np.random.default_rng(43)
    return rng.standard_normal(EMBEDDING_DIM).astype(np.float32)


@pytest.fixture()
def dummy_structural_features() -> np.ndarray:
    rng = np.random.default_rng(44)
    return rng.standard_normal(STRUCTURAL_DIM).astype(np.float32)


@pytest.fixture()
def mini_pdb_file(tmp_path: Path) -> Path:
    """A minimal PDB file with a 5-residue chain A (Cα only)."""
    pdb_text = textwrap.dedent("""\
        ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C
        ATOM      2  CA  GLY A   2       2.000   1.000   0.000  1.00  0.00           C
        ATOM      3  CA  VAL A   3       3.000   2.000   1.000  1.00  0.00           C
        ATOM      4  CA  LEU A   4       4.000   3.000   1.000  1.00  0.00           C
        ATOM      5  CA  ILE A   5       5.000   4.000   2.000  1.00  0.00           C
        END
    """)
    p = tmp_path / "mini.pdb"
    p.write_text(pdb_text)
    return p
