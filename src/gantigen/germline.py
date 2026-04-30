"""Germline framework sequences and CDR grafting utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from gantigen.cdr import CDRs, number_sequence

logger = logging.getLogger(__name__)

# Common human IGHV germline sequences (IMGT numbering)
# Source: IMGT database - most frequently used germlines
GERMLINE_SEQUENCES = {
    "IGHV1-69*01": (
        "QVQLVQSGAEVKKPGASVKVSCKASGYTFTGYYMHWVRQAPGQGLEWMGWINPNSGGTNYAQKFQGRVTMTRDTSISTAYMELSRLRSDDTAVYYCAR"
    ),
    "IGHV1-18*01": (
        "QVQLQQSGPGLVKPSQTLSLTCAISGDSVSSNSAAWNWIRQSPSRGLEWLGRTYYRSKWYNDYAVSVKSRITINPDTSKNQFSLQLNSVTPEDTAVYYCAR"
    ),
    "IGHV3-23*01": (
        "EVQLLESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAR"
    ),
    "IGHV3-7*01": (
        "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMHWVRQAPGKGLEWVSGISGGGGDTYYAD SVKGRFTISRDNAKNSLYLQMNSLRAEDTAVYYCAR"
    ),
    "IGHV4-39*01": (
        "QVQLQESGPGLVKPSETLSLTCTVSGGSISSSSYYWGWIRQPPGKGLEWIGSIYYSGSTYYNPSLKSRVTISVDTSKNQFSLKLSSVTAADTAVYYCAR"
    ),
    "IGHV3-30*01": (
        "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAR"
    ),
    "IGHV5-51*01": (
        "EVQLVQSGAEVKKPGESLKISCKGSGYSFTSYWIGWVRQMPGKGLEWMGIIYPGDSDTRYSPSFQGQVTISADKSISTAYLQWSSLKASDTAMYYCAR"
    ),
}

# Constant region for completing heavy chains (CH1)
CONSTANT_REGION_CH1 = "WGQGTLVTVSS"


@dataclass
class GraftedAntibody:
    """Result of grafting CDRs onto a germline framework."""

    full_sequence: str
    germline_name: str
    cdr1: str
    cdr2: str
    cdr3: str
    framework: str

    def __repr__(self) -> str:
        return f"GraftedAntibody(germline={self.germline_name}, len={len(self.full_sequence)})"


def graft_cdrs_onto_germline(
    cdr1: str,
    cdr2: str,
    cdr3: str,
    germline_name: str = "IGHV1-69*01",
    scheme: str = "imgt",
) -> GraftedAntibody | None:
    """Graft CDR sequences onto a germline framework.

    Parameters
    ----------
    cdr1, cdr2, cdr3:
        CDR sequences to graft.
    germline_name:
        Name of the germline framework to use.
    scheme:
        Numbering scheme ('imgt', 'chothia', 'kabat').

    Returns
    -------
    GraftedAntibody object or None if grafting failed.
    """
    if germline_name not in GERMLINE_SEQUENCES:
        logger.error(f"Unknown germline: {germline_name}")
        return None

    germline_seq = GERMLINE_SEQUENCES[germline_name]

    # Number the germline sequence
    result = number_sequence(germline_seq, scheme=scheme)
    if not result:
        logger.error(f"Failed to number germline {germline_name}")
        return None

    numbering = result["numbering"]

    # Build position map: position_num -> amino_acid
    pos_map: dict[int, str] = {}
    for (pos_num, insertion), aa in numbering:
        pos_map[pos_num] = aa

    # Define CDR positions according to IMGT scheme
    if scheme == "imgt":
        cdr_positions = {
            "cdr1": list(range(27, 39)),  # positions 27-38
            "cdr2": list(range(56, 66)),  # positions 56-65
            "cdr3": list(range(105, 118)),  # positions 105-117
        }
    else:
        # For other schemes, use approximate ranges
        logger.warning(f"CDR grafting for {scheme} scheme uses approximate positions")
        cdr_positions = {
            "cdr1": list(range(26, 33)),
            "cdr2": list(range(52, 57)),
            "cdr3": list(range(95, 103)),
        }

    # Graft CDRs into the position map
    # CDR1
    cdr1_len = len(cdr1)
    for i, aa in enumerate(cdr1):
        if i < len(cdr_positions["cdr1"]):
            pos_map[cdr_positions["cdr1"][i]] = aa

    # CDR2
    cdr2_len = len(cdr2)
    for i, aa in enumerate(cdr2):
        if i < len(cdr_positions["cdr2"]):
            pos_map[cdr_positions["cdr2"][i]] = aa

    # CDR3
    cdr3_len = len(cdr3)
    for i, aa in enumerate(cdr3):
        if i < len(cdr_positions["cdr3"]):
            pos_map[cdr_positions["cdr3"][i]] = aa

    # Reconstruct the sequence from the position map
    max_pos = max(pos for (pos, _), _ in numbering)
    grafted_seq = "".join(pos_map.get(i, "") for i in range(1, max_pos + 1))

    # Remove any gaps
    grafted_seq = grafted_seq.replace("-", "")

    # Add constant region
    full_seq = grafted_seq + CONSTANT_REGION_CH1

    return GraftedAntibody(
        full_sequence=full_seq,
        germline_name=germline_name,
        cdr1=cdr1,
        cdr2=cdr2,
        cdr3=cdr3,
        framework=germline_seq,
    )


def graft_cdrs_from_cdr_object(
    cdrs: CDRs,
    germline_name: str = "IGHV1-69*01",
) -> GraftedAntibody | None:
    """Convenience function to graft CDRs from a CDRs object.

    Parameters
    ----------
    cdrs:
        CDRs object containing cdr1, cdr2, cdr3.
    germline_name:
        Name of the germline framework to use.

    Returns
    -------
    GraftedAntibody object or None if grafting failed.
    """
    return graft_cdrs_onto_germline(
        cdr1=cdrs.cdr1,
        cdr2=cdrs.cdr2,
        cdr3=cdrs.cdr3,
        germline_name=germline_name,
        scheme=cdrs.scheme,
    )


def list_germlines() -> list[str]:
    """Return list of available germline names."""
    return list(GERMLINE_SEQUENCES.keys())


def get_germline_sequence(germline_name: str) -> str | None:
    """Get the sequence for a specific germline."""
    return GERMLINE_SEQUENCES.get(germline_name)
