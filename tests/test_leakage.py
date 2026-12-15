"""Gate 1 automated leakage verification suite.

Verifies that every generated split manifest across Tier A and Tier B satisfies:
  1. Zero index overlap and zero exact sequence duplicates across train_fit / val / test.
  2. Strict global Needleman-Wunsch identity bounds:
       - homology_60: max_id(test -> train) <= 0.60 AND max_id(val -> train_fit) <= 0.60
       - homology_40: max_id(test -> train) <= 0.40 AND max_id(val -> train_fit) <= 0.40
  3. Non-degenerate class presence in both train and test folds.
  4. Measurable homology leakage under random 80/20 splits (sanity check on RQ1 premise).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amp_hemolytic_audit.config import DATA_PROCESSED_DIR, DATA_SPLITS_DIR, SPLIT_SEEDS
from amp_hemolytic_audit.data.homology_split import compute_max_id_to_train

TIER_SPECS = [
    ("tier_a_hemopi2", DATA_PROCESSED_DIR / "hemopi2_curated.csv"),
    ("tier_b_selectivity", DATA_PROCESSED_DIR / "selectivity_dbaasp_curated.csv"),
]


def _load_tier_artifacts(tier_name: str, csv_path: Path) -> tuple[pd.DataFrame, dict, np.ndarray]:
    manifest_path = DATA_SPLITS_DIR / f"{tier_name}_splits.json"
    matrix_path = DATA_SPLITS_DIR / f"{tier_name}_nw_identity.npy"
    assert csv_path.exists(), f"Missing curated CSV: {csv_path}"
    assert manifest_path.exists(), f"Missing split manifest: {manifest_path}"
    assert matrix_path.exists(), f"Missing NW identity matrix: {matrix_path}"

    df = pd.read_csv(csv_path)
    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    id_mat = np.load(matrix_path)
    return df, manifest, id_mat


@pytest.mark.parametrize(("tier_name", "csv_path"), TIER_SPECS)
def test_zero_exact_duplicates_and_disjoint_partitions(tier_name: str, csv_path: Path) -> None:
    """No sequence or row index may appear in more than one partition."""
    df, manifest, _ = _load_tier_artifacts(tier_name, csv_path)
    assert df["sequence"].is_unique, f"{tier_name} contains duplicate primary sequences!"

    seqs = df["sequence"].to_numpy()
    for regime, seed_map in manifest["regimes"].items():
        for seed in SPLIT_SEEDS:
            split = seed_map[str(seed)]
            tr = set(split["train_fit"])
            va = set(split["val"])
            te = set(split["test"])

            assert len(tr) > 0 and len(va) > 0 and len(te) > 0, f"Empty fold in {tier_name}/{regime}/{seed}"
            assert tr.isdisjoint(va), f"train_fit/val index overlap in {tier_name}/{regime}/{seed}"
            assert tr.isdisjoint(te), f"train_fit/test index overlap in {tier_name}/{regime}/{seed}"
            assert va.isdisjoint(te), f"val/test index overlap in {tier_name}/{regime}/{seed}"

            # Sequence-level disjointness check
            assert set(seqs[list(tr)]).isdisjoint(set(seqs[list(te)]))
            assert set(seqs[list(va)]).isdisjoint(set(seqs[list(te)]))
            assert set(seqs[list(tr)]).isdisjoint(set(seqs[list(va)]))


@pytest.mark.parametrize(("tier_name", "csv_path"), TIER_SPECS)
@pytest.mark.parametrize(("regime", "threshold"), [("homology_60", 0.60), ("homology_40", 0.40)])
def test_strict_homology_identity_ceiling(
    tier_name: str,
    csv_path: Path,
    regime: str,
    threshold: float,
) -> None:
    """Every test and inner-val sequence must obey max_id <= threshold against its training set."""
    _, manifest, id_mat = _load_tier_artifacts(tier_name, csv_path)
    eps = 1e-6

    for seed in SPLIT_SEEDS:
        split = manifest["regimes"][regime][str(seed)]
        outer_train = split["train_fit"] + split["val"]
        outer_max = compute_max_id_to_train(id_mat, outer_train, split["test"])
        inner_max = compute_max_id_to_train(id_mat, split["train_fit"], split["val"])

        assert float(outer_max.max()) <= threshold + eps, (
            f"Outer leakage in {tier_name}/{regime}/seed={seed}: max_id={outer_max.max():.4f} > {threshold}"
        )
        assert float(inner_max.max()) <= threshold + eps, (
            f"Inner val leakage in {tier_name}/{regime}/seed={seed}: max_id={inner_max.max():.4f} > {threshold}"
        )


@pytest.mark.parametrize(("tier_name", "csv_path"), TIER_SPECS)
def test_random_split_exhibits_homology_leakage(tier_name: str, csv_path: Path) -> None:
    """Sanity check: unclustered random 80/20 splits genuinely leak high-identity homologues."""
    _, manifest, id_mat = _load_tier_artifacts(tier_name, csv_path)
    p90_values = []
    for seed in SPLIT_SEEDS:
        split = manifest["regimes"]["random"][str(seed)]
        max_ids = compute_max_id_to_train(id_mat, split["train_fit"] + split["val"], split["test"])
        p90_values.append(float(np.percentile(max_ids, 90)))

    assert np.mean(p90_values) > 0.70, (
        f"Expected strong random-split homology leakage (p90 > 0.70), got {np.mean(p90_values):.3f}"
    )


@pytest.mark.parametrize(("tier_name", "csv_path"), TIER_SPECS)
def test_both_classes_present_in_all_folds(tier_name: str, csv_path: Path) -> None:
    """Every train_fit, val, and test partition must contain both hemolytic and non-hemolytic classes."""
    df, manifest, _ = _load_tier_artifacts(tier_name, csv_path)
    labels = df["label"].to_numpy(dtype=int)

    for regime, seed_map in manifest["regimes"].items():
        for seed in SPLIT_SEEDS:
            split = seed_map[str(seed)]
            for part_name in ("train_fit", "val", "test"):
                part_labels = labels[split[part_name]]
                assert len(np.unique(part_labels)) == 2, (
                    f"Single-class fold in {tier_name}/{regime}/seed={seed}/{part_name}"
                )
