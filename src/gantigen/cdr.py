"""CDR extraction and numbering using ANARCI."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# IMGT CDR definitions for heavy chain
IMGT_CDR_RANGES = {
    "cdr1": (27, 38),
    "cdr2": (56, 65),
    "cdr3": (105, 117),
}


@dataclass
class CDRs:
    """CDR sequences extracted from an antibody sequence."""

    cdr1: str
    cdr2: str
    cdr3: str
    chain_type: str
    scheme: str
    full_sequence: str

    @property
    def cdrs_concatenated(self) -> str:
        """Return CDR1+CDR2+CDR3 concatenated."""
        return self.cdr1 + self.cdr2 + self.cdr3

    def __repr__(self) -> str:
        return (
            f"CDRs(chain={self.chain_type}, "
            f"cdr1={self.cdr1}, cdr2={self.cdr2}, cdr3={self.cdr3})"
        )


def number_sequence(sequence: str, scheme: str = "imgt") -> dict | None:
    """Number an antibody sequence using ANARCI.

    Parameters
    ----------
    sequence:
        Amino acid sequence.
    scheme:
        Numbering scheme ('imgt', 'chothia', 'kabat').

    Returns
    -------
    Dictionary with numbering results or None if numbering failed.
    """
    from anarcii import Anarcii

    try:
        anarcii = Anarcii()
        results = anarcii.number([("query", sequence)])

        if "query" not in results:
            return None

        result = results["query"]
        if result.get("error") or not result.get("numbering"):
            return None

        # Convert to requested scheme if not already
        if result.get("scheme") != scheme:
            anarcii_scheme = Anarcii()
            converted = anarcii_scheme.to_scheme(results, scheme=scheme)
            if "query" in converted:
                result = converted["query"]

        return result
    except Exception as e:
        logger.warning(f"Failed to number sequence: {e}")
        return None


def extract_cdrs(sequence: str, scheme: str = "imgt") -> CDRs | None:
    """Extract CDR sequences from an antibody sequence.

    Parameters
    ----------
    sequence:
        Amino acid sequence.
    scheme:
        Numbering scheme ('imgt', 'chothia', 'kabat'). Default: 'imgt'.

    Returns
    -------
    CDRs object or None if extraction failed.
    """
    result = number_sequence(sequence, scheme=scheme)
    if not result:
        return None

    numbering = result["numbering"]
    chain_type = result.get("chain_type", "unknown")

    # Build position map: position_num -> amino_acid
    pos_map: dict[int, str] = {}
    for (pos_num, insertion), aa in numbering:
        if aa != "-":  # Skip gaps
            pos_map[pos_num] = aa

    # Extract CDRs based on scheme
    if scheme == "imgt":
        ranges = IMGT_CDR_RANGES
    elif scheme == "chothia":
        # Chothia CDR definitions for heavy chain
        ranges = {
            "cdr1": (26, 32),
            "cdr2": (52, 56),
            "cdr3": (95, 102),
        }
    elif scheme == "kabat":
        # Kabat CDR definitions for heavy chain
        ranges = {
            "cdr1": (31, 35),
            "cdr2": (50, 65),
            "cdr3": (95, 102),
        }
    else:
        logger.warning(f"Unknown scheme: {scheme}, using IMGT")
        ranges = IMGT_CDR_RANGES

    cdr1 = "".join(pos_map.get(i, "") for i in range(ranges["cdr1"][0], ranges["cdr1"][1] + 1))
    cdr2 = "".join(pos_map.get(i, "") for i in range(ranges["cdr2"][0], ranges["cdr2"][1] + 1))
    cdr3 = "".join(pos_map.get(i, "") for i in range(ranges["cdr3"][0], ranges["cdr3"][1] + 1))

    return CDRs(
        cdr1=cdr1,
        cdr2=cdr2,
        cdr3=cdr3,
        chain_type=chain_type,
        scheme=scheme,
        full_sequence=sequence,
    )


def extract_framework_regions(sequence: str, scheme: str = "imgt") -> dict[str, str] | None:
    """Extract framework regions from an antibody sequence.

    Parameters
    ----------
    sequence:
        Amino acid sequence.
    scheme:
        Numbering scheme ('imgt', 'chothia', 'kabat').

    Returns
    -------
    Dictionary with fr1, fr2, fr3, fr4 keys or None if extraction failed.
    """
    result = number_sequence(sequence, scheme=scheme)
    if not result:
        return None

    numbering = result["numbering"]

    # Build position map
    pos_map: dict[int, str] = {}
    for (pos_num, insertion), aa in numbering:
        if aa != "-":
            pos_map[pos_num] = aa

    if scheme == "imgt":
        # IMGT framework definitions
        fr_ranges = {
            "fr1": (1, 26),
            "fr2": (39, 55),
            "fr3": (66, 104),
            "fr4": (118, 128),
        }
    else:
        # Simplified for other schemes - can be extended
        logger.warning(f"Framework extraction for {scheme} not fully implemented, using approximate ranges")
        fr_ranges = {
            "fr1": (1, 25),
            "fr2": (36, 49),
            "fr3": (66, 94),
            "fr4": (103, 113),
        }

    return {
        region: "".join(pos_map.get(i, "") for i in range(start, end + 1))
        for region, (start, end) in fr_ranges.items()
    }
