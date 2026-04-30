"""Tests for gantibody.data.sabdab."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from gantigen.data.sabdab import (
    build_index,
    filter_protein_antigens,
    iter_entries,
    unique_pdb_ids,
)

SAMPLE_TSV = """\
pdb\tHchain\tLchain\tmodel\tantigen_type\tantigen_chain
1abc\tH\tL\t0\tprotein\tA
2def\tH\tL\t0\thapten\tB
3ghi\tH\tL\t0\tprotein\tC
4jkl\tH\tL\t0\tpeptide\tD
"""


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    import io

    return pd.read_csv(io.StringIO(SAMPLE_TSV), sep="\t")


class TestFilterProteinAntigens:
    def test_filters_correctly(self, sample_df):
        filtered = filter_protein_antigens(sample_df)
        assert len(filtered) == 2
        assert set(filtered["pdb"]) == {"1abc", "3ghi"}

    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=["pdb", "antigen_type"])
        filtered = filter_protein_antigens(df)
        assert len(filtered) == 0


class TestUniquePdbIds:
    def test_unique_and_sorted(self, sample_df):
        ids = unique_pdb_ids(sample_df)
        assert ids == ["1abc", "2def", "3ghi", "4jkl"]

    def test_deduplication(self):
        df = pd.DataFrame({"pdb": ["1abc", "1ABC", "2def"]})
        ids = unique_pdb_ids(df)
        assert ids == ["1abc", "2def"]


class TestBuildIndex:
    def test_creates_db(self, sample_df, tmp_data_dir):
        structures = tmp_data_dir / "structures"
        structures.mkdir()
        (structures / "1abc.cif").write_text("dummy")

        db_path = tmp_data_dir / "test.db"
        build_index(sample_df, structures, db_path)

        assert db_path.exists()
        conn = sqlite3.connect(str(db_path))
        count = conn.execute("SELECT count(*) FROM entries").fetchone()[0]
        conn.close()
        assert count == len(sample_df)

    def test_iter_entries(self, sample_df, tmp_data_dir):
        structures = tmp_data_dir / "structures"
        structures.mkdir()
        (structures / "1abc.cif").write_text("dummy")

        db_path = tmp_data_dir / "test.db"
        build_index(sample_df, structures, db_path)

        entries = list(iter_entries(db_path))
        # Only 1abc has a CIF file
        assert len(entries) == 1
        assert entries[0]["pdb"] == "1abc"
