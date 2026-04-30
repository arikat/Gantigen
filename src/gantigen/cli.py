"""Command-line interface for gantigen."""

from __future__ import annotations

import logging
from pathlib import Path

import click
import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(package_name="gantigen")
def cli() -> None:
    """gantigen -- structure-aware and dynamics-aware antibody generation via Conditional WGAN-GP."""


# -----------------------------------------------------------------------
# download
# -----------------------------------------------------------------------


@cli.command()
@click.option(
    "--output-dir",
    type=click.Path(),
    default="./data",
    show_default=True,
    help="Directory to store downloaded data.",
)
@click.option(
    "--max-structures",
    type=int,
    default=None,
    help="Limit the number of PDB structures to download (useful for testing).",
)
def download(output_dir: str, max_structures: int | None) -> None:
    """Download antibody-antigen data from SAbDab and RCSB PDB."""
    from gantigen.data.sabdab import fetch_all

    db_path = fetch_all(Path(output_dir), max_structures=max_structures)
    click.echo(f"Done. Index at {db_path}")


# -----------------------------------------------------------------------
# preprocess
# -----------------------------------------------------------------------


def _entry_key(entry: dict) -> str:
    """Unique key for deduplicating processed entries across restarts."""
    pdb = entry.get("pdb", "")
    hc = entry.get("hchain", "")
    ag = entry.get("antigen_chain", "")
    return f"{pdb}|{hc}|{ag}"


# ------------------------------------------------------------------
# Phase-1 checkpoint: structural features + sequences (no embeddings)
# ------------------------------------------------------------------

def _save_phase1_checkpoint(ckpt_path: Path, pending: list[dict]) -> None:
    """Save phase-1 results (structural features + sequences) to disk."""
    import h5py as _h5

    if not pending:
        return

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    dt = _h5.string_dtype(encoding="utf-8")

    with _h5.File(ckpt_path, "w") as f:
        f.create_dataset("ab_structures", data=np.stack([r["ab_feat"] for r in pending]).astype(np.float32))
        f.create_dataset("ag_structures", data=np.stack([r["ag_feat"] for r in pending]).astype(np.float32))
        f.create_dataset("ab_sequences", data=[r["ab_seq"] for r in pending], dtype=dt)
        f.create_dataset("ag_sequences", data=[r["ag_seq"] for r in pending], dtype=dt)
        f.create_dataset("pdb_ids", data=[r["pdb"] for r in pending], dtype=dt)
        f.create_dataset("keys", data=[r["key"] for r in pending], dtype=dt)

    logger.info("Phase-1 checkpoint saved: %d entries → %s", len(pending), ckpt_path)


def _load_phase1_checkpoint(ckpt_path: Path) -> list[dict] | None:
    """Load phase-1 checkpoint. Returns list of pending dicts, or None."""
    import h5py as _h5

    if not ckpt_path.exists():
        return None

    with _h5.File(ckpt_path, "r") as f:
        ab_structs = list(f["ab_structures"][:])
        ag_structs = list(f["ag_structures"][:])
        ab_seqs = [s.decode() if isinstance(s, bytes) else s for s in f["ab_sequences"][:]]
        ag_seqs = [s.decode() if isinstance(s, bytes) else s for s in f["ag_sequences"][:]]
        pdbs = [s.decode() if isinstance(s, bytes) else s for s in f["pdb_ids"][:]]
        keys = [s.decode() if isinstance(s, bytes) else s for s in f["keys"][:]]

    pending = [
        {"key": k, "pdb": p, "ab_seq": ab, "ag_seq": ag, "ab_feat": abf, "ag_feat": agf}
        for k, p, ab, ag, abf, agf in zip(keys, pdbs, ab_seqs, ag_seqs, ab_structs, ag_structs)
    ]
    logger.info("Resumed phase-1 checkpoint: %d entries ready for embedding (%s)", len(pending), ckpt_path)
    return pending


# ------------------------------------------------------------------
# Final checkpoint: fully assembled results
# ------------------------------------------------------------------

def _load_final_checkpoint(ckpt_path: Path) -> dict:
    """Load a fully-assembled preprocessing checkpoint."""
    import h5py as _h5

    if not ckpt_path.exists():
        return {}

    with _h5.File(ckpt_path, "r") as f:
        n = f["antibody_embeddings"].shape[0]
        data = {
            "ab_embeddings": list(f["antibody_embeddings"][:]),
            "ab_structures": list(f["antibody_structures"][:]),
            "ag_embeddings": list(f["antigen_embeddings"][:]),
            "ag_structures": list(f["antigen_structures"][:]),
            "ab_sequences": [s.decode() if isinstance(s, bytes) else s for s in f["antibody_sequences"][:]],
            "ag_sequences": [s.decode() if isinstance(s, bytes) else s for s in f["antigen_sequences"][:]],
            "pdb_ids": [s.decode() if isinstance(s, bytes) else s for s in f["pdb_ids"][:]],
            "processed_keys": set(
                s.decode() if isinstance(s, bytes) else s for s in f["processed_keys"][:]
            ),
        }
        # Load CDR sequences if available
        if "ab_cdr_sequences" in f:
            data["ab_cdr_sequences"] = [s.decode() if isinstance(s, bytes) else s for s in f["ab_cdr_sequences"][:]]

    logger.info("Resumed from final checkpoint: %d fully processed entries (%s)", n, ckpt_path)
    return data


def _save_final_checkpoint(
    ckpt_path: Path,
    ab_embeddings, ab_structures, ag_embeddings, ag_structures,
    ab_sequences, ag_sequences, pdb_ids, processed_keys,
    ab_cdr_sequences=None,
) -> None:
    """Save fully-assembled preprocessing progress."""
    import h5py as _h5

    n = len(ab_embeddings)
    if n == 0:
        return

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    dt = _h5.string_dtype(encoding="utf-8")

    with _h5.File(ckpt_path, "w") as f:
        f.create_dataset("antibody_embeddings", data=np.stack(ab_embeddings).astype(np.float32))
        f.create_dataset("antibody_structures", data=np.stack(ab_structures).astype(np.float32))
        f.create_dataset("antigen_embeddings", data=np.stack(ag_embeddings).astype(np.float32))
        f.create_dataset("antigen_structures", data=np.stack(ag_structures).astype(np.float32))
        f.create_dataset("antibody_sequences", data=ab_sequences, dtype=dt)
        f.create_dataset("antigen_sequences", data=ag_sequences, dtype=dt)
        f.create_dataset("pdb_ids", data=pdb_ids, dtype=dt)
        f.create_dataset("processed_keys", data=sorted(processed_keys), dtype=dt)
        if ab_cdr_sequences is not None:
            f.create_dataset("ab_cdr_sequences", data=ab_cdr_sequences, dtype=dt)

    logger.info("Final checkpoint saved: %d entries → %s", n, ckpt_path)


def _save_modes_checkpoint(ckpt_path: Path, modes_data: dict) -> None:
    """Save mode computation checkpoint."""
    import h5py as _h5

    if not modes_data:
        return

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    dt = _h5.string_dtype(encoding="utf-8")

    with _h5.File(ckpt_path, "w") as f:
        pdb_ids = list(modes_data.keys())
        n = len(pdb_ids)

        mode_features = np.zeros((n, 20), dtype=np.float32)
        has_modes = np.zeros(n, dtype=bool)

        for i, pdb_id in enumerate(pdb_ids):
            if modes_data[pdb_id] is not None:
                mode_features[i] = modes_data[pdb_id]
                has_modes[i] = True

        f.create_dataset("pdb_ids", data=pdb_ids, dtype=dt)
        f.create_dataset("mode_features", data=mode_features)
        f.create_dataset("has_modes", data=has_modes)

    logger.info("Modes checkpoint saved: %d entries → %s", n, ckpt_path)


def _load_modes_checkpoint(ckpt_path: Path) -> dict:
    """Load mode computation checkpoint."""
    import h5py as _h5

    if not ckpt_path.exists():
        return {}

    with _h5.File(ckpt_path, "r") as f:
        pdb_ids = [s.decode() if isinstance(s, bytes) else s for s in f["pdb_ids"][:]]
        mode_features = f["mode_features"][:]
        has_modes = f["has_modes"][:]

    modes_data = {}
    for i, pdb_id in enumerate(pdb_ids):
        if has_modes[i]:
            modes_data[pdb_id] = mode_features[i]
        else:
            modes_data[pdb_id] = None

    logger.info("Resumed modes checkpoint: %d entries (%d with modes)", len(modes_data), has_modes.sum())
    return modes_data


PHASE1_CHECKPOINT_EVERY = 500
MODES_CHECKPOINT_EVERY = 100


@cli.command()
@click.option("--data-dir", type=click.Path(exists=True), default="./data", show_default=True)
@click.option("--amplify-model", default="chandar-lab/AMPLIFY_350M", show_default=True)
@click.option("--device", default=None, help="Torch device (auto-detected if omitted).")
@click.option("--batch-size", type=int, default=8, show_default=True)
@click.option("--extract-cdrs", is_flag=True, default=False, help="Extract CDR sequences from antibodies.")
@click.option("--compute-modes", is_flag=True, default=False, help="Compute normal modes for CDR-H3 regions.")
@click.option("--modes-n-modes", type=int, default=10, show_default=True, help="Number of modes to compute.")
@click.option("--modes-cutoff", type=float, default=13.0, show_default=True, help="ANM cutoff distance (Å).")
def preprocess(data_dir: str, amplify_model: str, device: str | None, batch_size: int, extract_cdrs: bool, compute_modes: bool, modes_n_modes: int, modes_cutoff: float) -> None:
    """Compute AMPLIFY embeddings and structural features for all entries.

    Progress is checkpointed after each phase so a crash does not lose work.
    Re-running this command resumes from the last checkpoint automatically.
    """
    from gantigen.data.sabdab import iter_entries
    from gantigen.data.structure import (
        parse_structure,
        build_cif_chain_map,
        resolve_chain_id,
        extract_ca_coords,
        ca_distance_matrix,
        structural_features,
        extract_sequence,
        STRUCTURAL_DIM,
    )
    from gantigen.data.dataset import build_dataset_h5
    from gantigen.embeddings.amplify import AMPLIFYEmbedder

    data_path = Path(data_dir)
    db_path = data_path / "index.db"
    if not db_path.exists():
        raise click.ClickException(f"Index not found at {db_path}. Run 'gantibody download' first.")

    p1_ckpt_path = data_path / "preprocess_p1_checkpoint.h5"
    final_ckpt_path = data_path / "preprocess_final_checkpoint.h5"

    # ------------------------------------------------------------------
    # Phase 1: structural features + sequence extraction
    #   Checkpointed every 500 entries so a crash doesn't lose hours.
    #   If a phase-1 checkpoint exists, skip this entirely.
    # ------------------------------------------------------------------
    pending = _load_phase1_checkpoint(p1_ckpt_path)

    if pending is None:
        entries = list(iter_entries(db_path))

        # If we have a final checkpoint from a previous partial run,
        # load its processed keys so we skip those entries.
        final_ckpt = _load_final_checkpoint(final_ckpt_path)
        already_done: set[str] = final_ckpt.get("processed_keys", set())

        logger.info("Phase 1: parsing %d entries (%d already fully processed)", len(entries), len(already_done))

        pending = []
        skipped = 0
        errors: dict[str, int] = {}

        for entry in tqdm(entries, desc="Phase 1: structures"):
            key = _entry_key(entry)
            if key in already_done:
                continue

            cif_path = entry.get("cif_path")
            if not cif_path or not Path(cif_path).exists():
                skipped += 1
                continue
            hchain = entry.get("hchain", "").strip()
            ag_chain = entry.get("antigen_chain", "").strip()
            if not hchain or not ag_chain or hchain.lower() == "nan" or ag_chain.lower() == "nan":
                skipped += 1
                continue

            pdb = entry.get("pdb", "???")

            structure = parse_structure(cif_path)
            chain_map = build_cif_chain_map(cif_path)

            available_chains = [c.id for c in structure[0].get_chains()]

            resolved_hc = resolve_chain_id(hchain, available_chains, chain_map)
            if resolved_hc is None:
                msg = f"{pdb}: heavy chain '{hchain}' not in structure (has {available_chains})"
                logger.warning(msg)
                errors["chain_missing_hc"] = errors.get("chain_missing_hc", 0) + 1
                continue

            resolved_ag = resolve_chain_id(ag_chain, available_chains, chain_map)
            if resolved_ag is None:
                msg = f"{pdb}: antigen chain '{ag_chain}' not in structure (has {available_chains})"
                logger.warning(msg)
                errors["chain_missing_ag"] = errors.get("chain_missing_ag", 0) + 1
                continue

            ab_seq = extract_sequence(structure, resolved_hc, model_idx=0)
            ag_seq = extract_sequence(structure, resolved_ag, model_idx=0)
            if len(ab_seq) < 10 or len(ag_seq) < 10:
                logger.warning("%s: sequence too short (ab=%d, ag=%d)", pdb, len(ab_seq), len(ag_seq))
                skipped += 1
                continue

            ab_coords = extract_ca_coords(structure, resolved_hc, model_idx=0)
            ab_dmat = ca_distance_matrix(ab_coords)
            ab_feat = structural_features(ab_coords, ab_dmat)

            ag_coords = extract_ca_coords(structure, resolved_ag, model_idx=0)
            ag_dmat = ca_distance_matrix(ag_coords)
            ag_feat = structural_features(ag_coords, ag_dmat)

            pending.append({
                "key": key, "pdb": pdb,
                "ab_seq": ab_seq, "ag_seq": ag_seq,
                "ab_feat": ab_feat, "ag_feat": ag_feat,
            })

            if len(pending) % PHASE1_CHECKPOINT_EVERY == 0:
                _save_phase1_checkpoint(p1_ckpt_path, pending)

        logger.info(
            "Phase 1 done: %d entries ready for embedding, %d skipped, %d error types",
            len(pending), skipped, len(errors),
        )
        if errors:
            for err_type, count in sorted(errors.items(), key=lambda x: -x[1])[:20]:
                logger.info("  %s: %d occurrences", err_type, count)

        _save_phase1_checkpoint(p1_ckpt_path, pending)

    # ------------------------------------------------------------------
    # Phase 1b: Compute normal modes (OPTIONAL)
    # ------------------------------------------------------------------
    if compute_modes and pending:
        from gantigen.dynamics.modes import extract_cdr_h3_coords, compute_antibody_modes
        from gantigen.dynamics.features import extract_mode_features
        from gantigen.data.structure import parse_structure

        modes_ckpt_path = data_path / "preprocess_modes_checkpoint.h5"
        already_computed = _load_modes_checkpoint(modes_ckpt_path)

        logger.info("Phase 1b: Computing normal modes for CDR-H3")

        modes_by_pdb = {}
        full_modes_data = {}  # Store full eigenvectors for RMSIP
        mode_failures = {
            'total': 0,
            'success': 0,
            'anarci_failed': 0,
            'cdr_not_found': 0,
            'too_short': 0,
            'anm_failed': 0,
        }

        for rec in tqdm(pending, desc="Phase 1b: Normal modes"):
            pdb = rec["pdb"]
            mode_failures['total'] += 1

            # Check if already computed
            if pdb in already_computed:
                modes_by_pdb[pdb] = already_computed[pdb]
                if already_computed[pdb] is not None:
                    mode_failures['success'] += 1
                continue

            # Parse structure (reuse from Phase 1 if possible)
            cif_path = None
            for entry in iter_entries(db_path):
                if entry.get("pdb") == pdb:
                    cif_path = entry.get("cif_path")
                    break

            if not cif_path or not Path(cif_path).exists():
                modes_by_pdb[pdb] = None
                continue

            try:
                structure = parse_structure(cif_path)

                # Extract CDR-H3 coordinates
                coords, imgt_pos, struct_idx = extract_cdr_h3_coords(
                    structure=structure,
                    chain_id=rec.get("hchain", "H"),
                    ab_sequence=rec["ab_seq"],
                    model_idx=0,
                    scheme='imgt',
                )

                if coords is None:
                    if imgt_pos is None:
                        mode_failures['anarci_failed'] += 1
                    elif len(coords) < 5 if coords is not None else True:
                        mode_failures['too_short'] += 1
                    else:
                        mode_failures['cdr_not_found'] += 1
                    modes_by_pdb[pdb] = None
                    continue

                # Compute normal modes
                eigvecs, eigvals, coll = compute_antibody_modes(
                    coords=coords,
                    n_modes=modes_n_modes,
                    cutoff=modes_cutoff,
                )

                # Extract features
                mode_feats = extract_mode_features(eigvecs, eigvals, coll)
                modes_by_pdb[pdb] = mode_feats

                # Store full mode data for dynamics analysis
                full_modes_data[pdb] = {
                    'eigenvectors': eigvecs,
                    'eigenvalues': eigvals,
                    'collectivity': coll,
                    'cdr_h3_length': coords.shape[0],
                }

                mode_failures['success'] += 1

            except Exception as e:
                logger.debug(f"Mode computation failed for {pdb}: {e}")
                mode_failures['anm_failed'] += 1
                modes_by_pdb[pdb] = None

            # Checkpoint periodically
            if len(modes_by_pdb) % MODES_CHECKPOINT_EVERY == 0:
                _save_modes_checkpoint(modes_ckpt_path, modes_by_pdb)

        # Final checkpoint
        _save_modes_checkpoint(modes_ckpt_path, modes_by_pdb)

        # Save full mode data for dynamics analysis
        modes_data_path = data_path / "dynamics_modes.h5"
        if full_modes_data:
            import h5py
            with h5py.File(modes_data_path, 'w') as f:
                dt = h5py.string_dtype(encoding='utf-8')
                pdb_ids_with_modes = list(full_modes_data.keys())
                cdr_h3_lengths = [full_modes_data[pdb]['cdr_h3_length'] for pdb in pdb_ids_with_modes]

                f.create_dataset('pdb_ids', data=pdb_ids_with_modes, dtype=dt)
                f.create_dataset('cdr_h3_lengths', data=np.array(cdr_h3_lengths, dtype=np.int32))

                # Store modes in groups by PDB ID
                for pdb_id, data in full_modes_data.items():
                    grp = f.create_group(f'modes/{pdb_id}')
                    grp.create_dataset('eigenvectors', data=data['eigenvectors'].astype(np.float32))
                    grp.create_dataset('eigenvalues', data=data['eigenvalues'].astype(np.float32))
                    grp.create_dataset('collectivity', data=data['collectivity'].astype(np.float32))

            logger.info(f"Saved full mode data to {modes_data_path}")

        logger.info(
            "Mode computation: %d/%d succeeded",
            mode_failures['success'], mode_failures['total']
        )
        logger.info("  ANARCI failures: %d", mode_failures['anarci_failed'])
        logger.info("  CDR not found: %d", mode_failures['cdr_not_found'])
        logger.info("  Too short: %d", mode_failures['too_short'])
        logger.info("  ANM failures: %d", mode_failures['anm_failed'])

    # Load any previously assembled results
    final_ckpt = _load_final_checkpoint(final_ckpt_path)
    ab_embeddings = final_ckpt.get("ab_embeddings", [])
    ab_structures = final_ckpt.get("ab_structures", [])
    ag_embeddings = final_ckpt.get("ag_embeddings", [])
    ag_structures = final_ckpt.get("ag_structures", [])
    ab_sequences = final_ckpt.get("ab_sequences", [])
    ag_sequences = final_ckpt.get("ag_sequences", [])
    pdb_ids_list = final_ckpt.get("pdb_ids", [])
    ab_cdr_sequences = final_ckpt.get("ab_cdr_sequences", []) if extract_cdrs else []
    ab_mode_features_list = final_ckpt.get("ab_mode_features", []) if compute_modes else []
    has_mode_features_list = final_ckpt.get("has_modes", []) if compute_modes else []
    processed_keys: set[str] = final_ckpt.get("processed_keys", set())
    resumed_count = len(ab_embeddings)

    if not pending and not ab_embeddings:
        raise click.ClickException("No valid entries found. All entries failed -- read the errors above.")

    # ------------------------------------------------------------------
    # Phase 2: batch AMPLIFY embeddings
    # ------------------------------------------------------------------
    if pending:
        embedder = AMPLIFYEmbedder(
            model_name=amplify_model,
            device=device,
            cache_path=data_path / "embeddings_cache.h5",
        )

        unique_seqs = list({rec["ab_seq"] for rec in pending} | {rec["ag_seq"] for rec in pending})
        cached = sum(1 for s in unique_seqs if s in embedder._cache)
        logger.info(
            "Phase 2: %d unique sequences to embed (%d cached, %d to compute)",
            len(unique_seqs), cached, len(unique_seqs) - cached,
        )

        emb_list = embedder.embed_batch(
            unique_seqs, batch_size=batch_size, show_progress=True,
        )
        seq_to_emb = dict(zip(unique_seqs, emb_list))
        embedder.save_cache()

        # ------------------------------------------------------------------
        # Phase 3: assemble results
        # ------------------------------------------------------------------
        if extract_cdrs:
            from gantigen.cdr import extract_cdrs as extract_cdr_seqs
            logger.info("Phase 3: assembling results and extracting CDRs")
        else:
            logger.info("Phase 3: assembling results")

        cdr_extraction_failures = 0
        for rec in tqdm(pending, desc="Phase 3: assembling"):
            ab_embeddings.append(seq_to_emb[rec["ab_seq"]])
            ab_structures.append(rec["ab_feat"])
            ag_embeddings.append(seq_to_emb[rec["ag_seq"]])
            ag_structures.append(rec["ag_feat"])
            ab_sequences.append(rec["ab_seq"])
            ag_sequences.append(rec["ag_seq"])
            pdb_ids_list.append(rec["pdb"])
            processed_keys.add(rec["key"])

            if extract_cdrs:
                cdrs = extract_cdr_seqs(rec["ab_seq"], scheme="imgt")
                if cdrs:
                    ab_cdr_sequences.append(cdrs.cdrs_concatenated)
                else:
                    # If CDR extraction fails, use empty string as fallback
                    ab_cdr_sequences.append("")
                    cdr_extraction_failures += 1

        if extract_cdrs and cdr_extraction_failures > 0:
            logger.warning("CDR extraction failed for %d / %d antibodies", cdr_extraction_failures, len(pending))

            # Add mode features if computed
            if compute_modes:
                pdb = rec["pdb"]
                if pdb in modes_by_pdb and modes_by_pdb[pdb] is not None:
                    ab_mode_features_list.append(modes_by_pdb[pdb])
                    has_mode_features_list.append(True)
                else:
                    # Zero-fill for missing modes
                    ab_mode_features_list.append(np.zeros(20, dtype=np.float32))
                    has_mode_features_list.append(False)

    total = len(ab_embeddings)
    new_this_run = total - resumed_count
    logger.info("Finished: %d total (%d new + %d resumed)", total, new_this_run, resumed_count)

    if not ab_embeddings:
        raise click.ClickException("No valid entries found. All entries failed -- read the errors above.")

    out = build_dataset_h5(
        antibody_embeddings=np.stack(ab_embeddings),
        antibody_structures=np.stack(ab_structures),
        antigen_embeddings=np.stack(ag_embeddings),
        antigen_structures=np.stack(ag_structures),
        antibody_sequences=ab_sequences,
        antigen_sequences=ag_sequences,
        pdb_ids=pdb_ids_list,
        antibody_cdr_sequences=ab_cdr_sequences if extract_cdrs else None,
        antibody_mode_features=np.stack(ab_mode_features_list) if compute_modes and ab_mode_features_list else None,
        has_mode_features=np.array(has_mode_features_list, dtype=bool) if compute_modes and has_mode_features_list else None,
        output_path=data_path / "dataset.h5",
    )

    p1_ckpt_path.unlink(missing_ok=True)
    final_ckpt_path.unlink(missing_ok=True)
    click.echo(f"Dataset written to {out} ({total} pairs)")


# -----------------------------------------------------------------------
# train
# -----------------------------------------------------------------------


@cli.command()
@click.option("--data-dir", type=click.Path(exists=True), default="./data", show_default=True)
@click.option("--epochs", type=int, default=200, show_default=True)
@click.option("--batch-size", type=int, default=64, show_default=True)
@click.option("--lr", type=float, default=1e-4, show_default=True)
@click.option("--noise-dim", type=int, default=128, show_default=True)
@click.option("--n-critic", type=int, default=5, show_default=True)
@click.option("--gp-lambda", type=float, default=10.0, show_default=True)
@click.option("--device", default=None)
@click.option("--checkpoint-every", type=int, default=10, show_default=True)
def train(
    data_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    noise_dim: int,
    n_critic: int,
    gp_lambda: float,
    device: str | None,
    checkpoint_every: int,
) -> None:
    """Train the conditional WGAN-GP."""
    import torch
    from torch.utils.data import DataLoader
    from gantigen.data.dataset import AntibodyAntigenDataset
    from gantigen.models.generator import Generator
    from gantigen.models.discriminator import Critic
    from gantigen.models.trainer import Trainer

    data_path = Path(data_dir)
    h5 = data_path / "dataset.h5"
    if not h5.exists():
        raise click.ClickException(f"Dataset not found at {h5}. Run 'gantibody preprocess' first.")

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    dataset = AntibodyAntigenDataset(h5)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    generator = Generator(noise_dim=noise_dim)
    critic = Critic()
    trainer = Trainer(
        generator=generator,
        critic=critic,
        lr=lr,
        gp_lambda=gp_lambda,
        n_critic=n_critic,
        device=dev,
    )

    ckpt_dir = data_path / "checkpoints"
    trainer.fit(loader, epochs=epochs, checkpoint_dir=ckpt_dir, checkpoint_every=checkpoint_every)
    click.echo(f"Training complete. Checkpoints in {ckpt_dir}")


# -----------------------------------------------------------------------
# generate
# -----------------------------------------------------------------------


@cli.command()
@click.option("--antigen", required=True, help="Antigen amino-acid sequence or path to FASTA file.")
@click.option("--checkpoint", required=True, type=click.Path(exists=True))
@click.option("--dataset", "dataset_path", required=True, type=click.Path(exists=True), help="Path to dataset.h5")
@click.option("--n", type=int, default=100, show_default=True, help="Number of candidates to generate.")
@click.option("--output", type=click.Path(), default="results.csv", show_default=True)
@click.option("--amplify-model", default="chandar-lab/AMPLIFY_350M", show_default=True)
@click.option("--device", default=None)
@click.option("--germline", default=None, help="Germline to use for CDR grafting (e.g., 'IGHV1-69*01'). If specified, CDRs will be grafted onto this germline.")
def generate(
    antigen: str,
    checkpoint: str,
    dataset_path: str,
    n: int,
    output: str,
    amplify_model: str,
    device: str | None,
    germline: str | None,
) -> None:
    """Generate antibody candidates for a target antigen."""
    from gantigen.generate import AntibodyGenerator, encode_antigen
    from gantigen.embeddings.amplify import AMPLIFYEmbedder

    seq = _read_antigen(antigen)
    click.echo(f"Antigen sequence length: {len(seq)}")

    embedder = AMPLIFYEmbedder(model_name=amplify_model, device=device)
    condition = encode_antigen(seq, embedder)

    gen = AntibodyGenerator(
        checkpoint_path=checkpoint,
        dataset_h5_path=dataset_path,
        device=device,
    )
    df = gen.generate(condition, n=n, germline=germline)
    df.to_csv(output, index=False)

    if germline:
        click.echo(f"Wrote {len(df)} candidates to {output} (CDRs grafted onto {germline})")
    else:
        click.echo(f"Wrote {len(df)} candidates to {output}")


def _read_antigen(value: str) -> str:
    """If *value* looks like a file path, read the first FASTA sequence; else return as-is."""
    p = Path(value)
    if p.is_file():
        lines = p.read_text().splitlines()
        seq_lines = [l for l in lines if not l.startswith(">")]
        return "".join(seq_lines).strip()
    return value.strip()


# -----------------------------------------------------------------------
# analyze-dynamics
# -----------------------------------------------------------------------


@cli.command()
@click.option("--data-dir", type=click.Path(exists=True), default="./data", show_default=True)
@click.option("--rmsip-threshold", type=float, default=0.7, show_default=True, help="Minimum RMSIP for graph edges")
@click.option("--clustering-method", type=click.Choice(['louvain', 'spectral']), default='louvain', show_default=True)
@click.option("--n-clusters", type=int, default=10, show_default=True, help="Number of clusters (spectral only)")
@click.option("--strategy", type=click.Choice(['full', 'length_stratified']), default='length_stratified', show_default=True)
def analyze_dynamics(data_dir: str, rmsip_threshold: float, clustering_method: str, n_clusters: int, strategy: str):
    """Analyze antibody dynamics: compute RMSIP matrix and cluster by dynamical similarity."""
    import h5py
    import networkx as nx
    import json
    from gantigen.dynamics.similarity import compute_rmsip_matrix
    from gantigen.dynamics.graph import build_dynamics_graph
    from gantigen.dynamics.clustering import cluster_by_dynamics

    data_path = Path(data_dir)

    # 1. Load mode data from checkpoint
    modes_ckpt_path = data_path / "preprocess_modes_checkpoint.h5"
    if not modes_ckpt_path.exists():
        raise click.ClickException(
            f"Modes checkpoint not found at {modes_ckpt_path}. "
            "Run 'gantibody preprocess --compute-modes' first."
        )

    click.echo(f"Loading mode data from {modes_ckpt_path}")

    # Load full mode data (we need eigenvectors for RMSIP)
    # For now, we'll need to store full mode data separately
    # Let's use a simpler approach: save modes to separate HDF5 during preprocessing
    modes_data_path = data_path / "dynamics_modes.h5"

    if not modes_data_path.exists():
        raise click.ClickException(
            f"Full modes data not found at {modes_data_path}. "
            "This should be created during preprocessing with --compute-modes."
        )

    all_modes_data = {}
    with h5py.File(modes_data_path, 'r') as f:
        pdb_ids = [s.decode() if isinstance(s, bytes) else s for s in f['pdb_ids'][:]]
        cdr_h3_lengths = f['cdr_h3_lengths'][:]

        for i, pdb_id in enumerate(pdb_ids):
            if f'modes/{pdb_id}/eigenvectors' in f:
                all_modes_data[pdb_id] = {
                    'eigenvectors': f[f'modes/{pdb_id}/eigenvectors'][:].astype(np.float32),
                    'eigenvalues': f[f'modes/{pdb_id}/eigenvalues'][:].astype(np.float32),
                    'collectivity': f[f'modes/{pdb_id}/collectivity'][:].astype(np.float32),
                    'length': int(cdr_h3_lengths[i]),
                }

    click.echo(f"Loaded mode data for {len(all_modes_data)} antibodies")

    # 2. Compute RMSIP matrix
    click.echo(f"Computing RMSIP matrix (strategy: {strategy})...")
    rmsip_matrix, length_matched, pdb_ids_ordered = compute_rmsip_matrix(
        all_modes_data, strategy=strategy
    )

    # Save RMSIP matrix
    rmsip_path = data_path / "dynamics_rmsip.h5"
    with h5py.File(rmsip_path, 'w') as f:
        dt = h5py.string_dtype(encoding='utf-8')
        f.create_dataset('pdb_ids', data=pdb_ids_ordered, dtype=dt)
        f.create_dataset('rmsip_matrix', data=rmsip_matrix.astype(np.float32))
        f.create_dataset('length_matched', data=length_matched.astype(bool))

    click.echo(f"Saved RMSIP matrix to {rmsip_path}")

    # 3. Build dynamics graph
    click.echo(f"Building dynamics graph (threshold: {rmsip_threshold})...")
    G = build_dynamics_graph(rmsip_matrix, pdb_ids_ordered, all_modes_data, threshold=rmsip_threshold)

    # Save graph
    graph_path = data_path / "dynamics_graph.gpickle"
    nx.write_gpickle(G, graph_path)
    click.echo(f"Saved graph to {graph_path}")

    # 4. Cluster by dynamics
    click.echo(f"Clustering by dynamics (method: {clustering_method})...")
    clusters, cluster_stats = cluster_by_dynamics(G, method=clustering_method, n_clusters=n_clusters)

    # Save clusters
    clusters_path = data_path / "dynamics_clusters.json"
    clusters_data = {
        'method': clustering_method,
        'n_clusters': len(cluster_stats),
        'rmsip_threshold': rmsip_threshold,
        'clusters': {
            str(cid): {
                'size': stats['size'],
                'avg_flexibility': stats['avg_flexibility'],
                'std_flexibility': stats['std_flexibility'],
                'label': stats['label'],
                'members': stats['members'][:100],  # Limit to first 100 for JSON size
            }
            for cid, stats in cluster_stats.items()
        }
    }

    with open(clusters_path, 'w') as f:
        json.dump(clusters_data, f, indent=2)

    click.echo(f"Saved cluster assignments to {clusters_path}")
    click.echo(f"\nFound {len(cluster_stats)} dynamics clusters:")
    for cid, stats in sorted(cluster_stats.items()):
        click.echo(
            f"  Cluster {cid} ({stats['label']}): {stats['size']} members, "
            f"flexibility={stats['avg_flexibility']:.4f} ± {stats['std_flexibility']:.4f}"
        )
