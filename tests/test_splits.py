"""Tests for idsq.data.splits and idsq.data.diagnostics.

All fixtures use synthetic DatasetFrames; no real dataset files required.
"""

from __future__ import annotations

import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idsq.data.diagnostics import (
    TEST_RARE_NOTE_THRESHOLD,
    VALIDATION_RARE_WARN_THRESHOLD,
    compute_test_diagnostics,
    compute_train_split_diagnostics,
)
from idsq.data.frame import DatasetFrame
from idsq.data.splits import (
    LeakageError,
    NoLeakageAssertion,
    SeedBundle,
    SplitBundle,
    SplitConfig,
    SplitIndices,
    generate_splits,
    load_split_config,
)

# ---------------------------------------------------------------------------
# Synthetic fixture helpers
# ---------------------------------------------------------------------------

_DEFAULT_SEED = 42


def _make_frame(
    n: int = 200,
    attack_fraction: float = 0.4,
    n_rare: int = 10,
    seed: int = 0,
    dataset: str = "nsl_kdd",
) -> DatasetFrame:
    """Build a minimal synthetic DatasetFrame for split tests.

    Parameters
    ----------
    n:
        Total number of rows.
    attack_fraction:
        Fraction of rows with y=1.
    n_rare:
        Number of rows flagged as is_rare=True.
    seed:
        NumPy seed for reproducible construction.
    dataset:
        "nsl_kdd" or "unsw_nb15" (affects metadata column names).
    """
    rng = np.random.default_rng(seed)
    n_attack = int(n * attack_fraction)
    n_normal = n - n_attack
    y = np.array([0] * n_normal + [1] * n_attack, dtype=np.int8)
    rng.shuffle(y)

    is_rare = np.zeros(n, dtype=bool)
    rare_positions = rng.choice(n, size=min(n_rare, n), replace=False)
    is_rare[rare_positions] = True

    if dataset == "nsl_kdd":
        families = np.where(is_rare, "R2L", "DoS")
        meta = pd.DataFrame(
            {
                "attack_subtype": np.where(y == 0, "normal", "neptune"),
                "attack_family": np.where(y == 0, "Normal", families),
                "is_rare": is_rare,
                "difficulty": np.full(n, "21"),
            }
        )
        class_col = "attack_family"
    else:
        cats = np.where(is_rare, "Worms", "DoS")
        meta = pd.DataFrame(
            {
                "attack_cat": np.where(y == 0, "Normal", cats),
                "is_rare": is_rare,
            }
        )
        class_col = "attack_cat"

    X_raw = pd.DataFrame(
        rng.integers(0, 100, size=(n, 5)).astype(str),
        columns=[f"f{i}" for i in range(5)],
    )
    row_ids = pd.RangeIndex(n)

    return DatasetFrame(
        X_raw=X_raw,
        y=y,
        metadata=meta,
        row_ids=row_ids,
        dataset=dataset,
        split_name="train_fixture",
        source_path=Path("/dev/null"),
    )


def _make_split_config(
    seed: int = _DEFAULT_SEED,
    train_ratio: float = 0.80,
    val_select_ratio: float = 0.10,
    val_cal_ratio: float = 0.10,
) -> SplitConfig:
    return SplitConfig(
        train_model_ratio=train_ratio,
        validation_select_ratio=val_select_ratio,
        validation_calibration_threshold_ratio=val_cal_ratio,
        seeds=SeedBundle(
            main_split_seed=seed,
            primary_paired_seeds=(7, 21, 42),
            extra_classical_seeds=(13, 31),
        ),
    )


# ---------------------------------------------------------------------------
# load_split_config
# ---------------------------------------------------------------------------


class TestLoadSplitConfig:
    def test_loads_from_default(self) -> None:
        cfg = load_split_config()
        assert cfg.train_model_ratio == pytest.approx(0.80)
        assert cfg.validation_select_ratio == pytest.approx(0.10)
        assert cfg.validation_calibration_threshold_ratio == pytest.approx(0.10)
        assert cfg.seeds.main_split_seed == 42
        assert cfg.seeds.primary_paired_seeds == (7, 21, 42)
        assert cfg.seeds.extra_classical_seeds == (13, 31)

    def test_ratios_sum_to_one(self) -> None:
        cfg = load_split_config()
        total = (
            cfg.train_model_ratio
            + cfg.validation_select_ratio
            + cfg.validation_calibration_threshold_ratio
        )
        assert total == pytest.approx(1.0)

    def test_loads_from_custom_yaml(self, tmp_path: Path) -> None:
        yaml_text = textwrap.dedent(
            """\
            version: "1.0"
            ratios:
              train_model: 0.70
              validation_select: 0.15
              validation_calibration_threshold: 0.15
            seeds:
              main_split_seed: 7
              primary_paired_seeds: [1, 2, 3]
              extra_classical_seeds: [4, 5]
            """
        )
        p = tmp_path / "splits.yaml"
        p.write_text(yaml_text, encoding="utf-8")
        cfg = load_split_config(p)
        assert cfg.train_model_ratio == pytest.approx(0.70)
        assert cfg.seeds.main_split_seed == 7
        assert cfg.seeds.primary_paired_seeds == (1, 2, 3)

    def test_raises_on_missing_keys(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("version: '1.0'\n", encoding="utf-8")
        with pytest.raises(ValueError, match="'ratios' and 'seeds'"):
            load_split_config(p)


# ---------------------------------------------------------------------------
# generate_splits — sizes
# ---------------------------------------------------------------------------


class TestGenerateSplitSizes:
    def test_exact_total_coverage(self) -> None:
        frame = _make_frame(n=200)
        cfg = _make_split_config()
        bundle = generate_splits(frame, config=cfg)

        total = (
            len(bundle.train_model)
            + len(bundle.validation_select)
            + len(bundle.validation_calibration_threshold)
        )
        assert total == frame.n_samples

    def test_approximate_ratios(self) -> None:
        frame = _make_frame(n=1000)
        cfg = _make_split_config()
        bundle = generate_splits(frame, config=cfg)

        n = frame.n_samples
        # Allow ±3 rows (rounding) from expected sizes.
        assert abs(len(bundle.train_model) - int(0.80 * n)) <= 5
        assert abs(len(bundle.validation_select) - int(0.10 * n)) <= 5
        assert abs(
            len(bundle.validation_calibration_threshold) - int(0.10 * n)
        ) <= 5

    def test_validation_halves_equal(self) -> None:
        frame = _make_frame(n=1000)
        cfg = _make_split_config()
        bundle = generate_splits(frame, config=cfg)

        diff = abs(
            len(bundle.validation_select)
            - len(bundle.validation_calibration_threshold)
        )
        # The two halves should differ by at most 1 row.
        assert diff <= 1

    def test_source_n_recorded(self) -> None:
        frame = _make_frame(n=200)
        cfg = _make_split_config()
        bundle = generate_splits(frame, config=cfg)
        assert bundle.source_n == 200

    def test_seed_recorded(self) -> None:
        frame = _make_frame(n=200)
        cfg = _make_split_config(seed=99)
        bundle = generate_splits(frame, config=cfg)
        assert bundle.seed == 99

    def test_seed_override(self) -> None:
        frame = _make_frame(n=200)
        cfg = _make_split_config(seed=42)
        bundle = generate_splits(frame, config=cfg, seed=7)
        assert bundle.seed == 7


# ---------------------------------------------------------------------------
# generate_splits — partition overlap and coverage
# ---------------------------------------------------------------------------


class TestGenerateSplitIsolation:
    def _get_all_idx_sets(self, bundle: SplitBundle) -> tuple[set, set, set]:
        tm = set(bundle.train_model.indices.tolist())
        vs = set(bundle.validation_select.indices.tolist())
        vc = set(bundle.validation_calibration_threshold.indices.tolist())
        return tm, vs, vc

    def test_no_overlap_train_val_select(self) -> None:
        frame = _make_frame(n=300)
        bundle = generate_splits(frame, config=_make_split_config())
        tm, vs, _ = self._get_all_idx_sets(bundle)
        assert tm & vs == set()

    def test_no_overlap_train_val_cal(self) -> None:
        frame = _make_frame(n=300)
        bundle = generate_splits(frame, config=_make_split_config())
        tm, _, vc = self._get_all_idx_sets(bundle)
        assert tm & vc == set()

    def test_no_overlap_val_select_val_cal(self) -> None:
        frame = _make_frame(n=300)
        bundle = generate_splits(frame, config=_make_split_config())
        _, vs, vc = self._get_all_idx_sets(bundle)
        assert vs & vc == set()

    def test_union_covers_all_rows(self) -> None:
        frame = _make_frame(n=300)
        bundle = generate_splits(frame, config=_make_split_config())
        tm, vs, vc = self._get_all_idx_sets(bundle)
        assert tm | vs | vc == set(range(frame.n_samples))

    def test_indices_within_valid_range(self) -> None:
        frame = _make_frame(n=300)
        bundle = generate_splits(frame, config=_make_split_config())
        for split in (
            bundle.train_model,
            bundle.validation_select,
            bundle.validation_calibration_threshold,
        ):
            assert split.indices.min() >= 0
            assert split.indices.max() < frame.n_samples

    def test_indices_sorted(self) -> None:
        frame = _make_frame(n=300)
        bundle = generate_splits(frame, config=_make_split_config())
        for split in (
            bundle.train_model,
            bundle.validation_select,
            bundle.validation_calibration_threshold,
        ):
            assert list(split.indices) == sorted(split.indices.tolist())


# ---------------------------------------------------------------------------
# generate_splits — stratification
# ---------------------------------------------------------------------------


class TestGenerateSplitStratification:
    def _attack_rate(self, indices: np.ndarray, y: np.ndarray) -> float:
        return float(y[indices].mean())

    def test_attack_rate_similar_across_splits(self) -> None:
        """Each partition's attack rate should be close to the overall rate."""
        frame = _make_frame(n=1000, attack_fraction=0.4)
        bundle = generate_splits(frame, config=_make_split_config())

        overall_rate = float(frame.y.mean())
        for split in (
            bundle.train_model,
            bundle.validation_select,
            bundle.validation_calibration_threshold,
        ):
            rate = self._attack_rate(split.indices, frame.y)
            assert abs(rate - overall_rate) < 0.05, (
                f"Attack rate {rate:.3f} in '{split.name}' deviates too much "
                f"from overall {overall_rate:.3f}"
            )

    def test_deterministic_with_same_seed(self) -> None:
        frame = _make_frame(n=500)
        cfg = _make_split_config(seed=42)
        b1 = generate_splits(frame, config=cfg)
        b2 = generate_splits(frame, config=cfg)
        np.testing.assert_array_equal(
            b1.train_model.indices, b2.train_model.indices
        )

    def test_different_seeds_produce_different_splits(self) -> None:
        frame = _make_frame(n=500)
        b7 = generate_splits(frame, config=_make_split_config(seed=7))
        b21 = generate_splits(frame, config=_make_split_config(seed=21))
        # Very unlikely to be equal with different seeds.
        assert not np.array_equal(
            b7.train_model.indices, b21.train_model.indices
        )


# ---------------------------------------------------------------------------
# NoLeakageAssertion — from_bundle
# ---------------------------------------------------------------------------


class TestNoLeakageAssertionFromBundle:
    def test_from_bundle_covers_all_indices(self) -> None:
        frame = _make_frame(n=200)
        bundle = generate_splits(frame, config=_make_split_config())
        nla = NoLeakageAssertion.from_bundle(bundle)
        all_in_nla = (
            nla.train_model_idx
            | nla.validation_select_idx
            | nla.validation_calibration_threshold_idx
        )
        assert all_in_nla == set(range(frame.n_samples))

    def test_partitions_are_frozensets(self) -> None:
        frame = _make_frame(n=100)
        bundle = generate_splits(frame, config=_make_split_config())
        nla = NoLeakageAssertion.from_bundle(bundle)
        assert isinstance(nla.train_model_idx, frozenset)
        assert isinstance(nla.validation_select_idx, frozenset)
        assert isinstance(nla.validation_calibration_threshold_idx, frozenset)


# ---------------------------------------------------------------------------
# NoLeakageAssertion — assertion passes
# ---------------------------------------------------------------------------


class TestNoLeakageAssertionPasses:
    @pytest.fixture()
    def nla_and_bundle(self) -> tuple[NoLeakageAssertion, SplitBundle]:
        frame = _make_frame(n=200)
        bundle = generate_splits(frame, config=_make_split_config())
        return NoLeakageAssertion.from_bundle(bundle), bundle

    def test_preprocessing_fit_passes_with_train_model(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        nla.assert_preprocessing_fit(bundle.train_model.indices)

    def test_encoder_fit_passes_with_train_model(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        nla.assert_encoder_fit(bundle.train_model.indices)

    def test_calibrator_fit_passes_with_val_cal(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        nla.assert_calibrator_fit(
            bundle.validation_calibration_threshold.indices
        )

    def test_threshold_selection_passes_with_val_cal(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        nla.assert_threshold_selection(
            bundle.validation_calibration_threshold.indices
        )

    def test_landmark_selection_passes_with_train_model(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        nla.assert_landmark_selection(bundle.train_model.indices)

    def test_test_isolation_passes_with_empty(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, _ = nla_and_bundle
        nla.assert_test_isolation([])  # no test rows used → OK

    def test_test_isolation_passes_with_empty_array(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, _ = nla_and_bundle
        nla.assert_test_isolation(np.array([], dtype=np.int64))

    def test_subset_of_train_model_passes_preprocessing(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        subset = bundle.train_model.indices[:5]
        nla.assert_preprocessing_fit(subset)

    def test_subset_of_val_cal_passes_calibrator(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        subset = bundle.validation_calibration_threshold.indices[:3]
        nla.assert_calibrator_fit(subset)


# ---------------------------------------------------------------------------
# NoLeakageAssertion — assertion fails (LeakageError)
# ---------------------------------------------------------------------------


class TestNoLeakageAssertionFails:
    @pytest.fixture()
    def nla_and_bundle(self) -> tuple[NoLeakageAssertion, SplitBundle]:
        frame = _make_frame(n=200)
        bundle = generate_splits(frame, config=_make_split_config())
        return NoLeakageAssertion.from_bundle(bundle), bundle

    def test_preprocessing_fit_fails_with_val_rows(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        # validation rows are not in train_model
        with pytest.raises(LeakageError, match="preprocessing_fit"):
            nla.assert_preprocessing_fit(
                bundle.validation_calibration_threshold.indices
            )

    def test_encoder_fit_fails_with_val_rows(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        with pytest.raises(LeakageError, match="encoder_fit"):
            nla.assert_encoder_fit(bundle.validation_select.indices)

    def test_calibrator_fit_fails_with_train_rows(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        with pytest.raises(LeakageError, match="calibrator_fit"):
            nla.assert_calibrator_fit(bundle.train_model.indices)

    def test_threshold_selection_fails_with_train_rows(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        with pytest.raises(LeakageError, match="threshold_selection"):
            nla.assert_threshold_selection(bundle.train_model.indices)

    def test_landmark_selection_fails_with_val_rows(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        with pytest.raises(LeakageError, match="landmark_selection"):
            nla.assert_landmark_selection(
                bundle.validation_calibration_threshold.indices
            )

    def test_test_isolation_fails_with_non_empty(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, _ = nla_and_bundle
        with pytest.raises(LeakageError, match="Test isolation"):
            nla.assert_test_isolation([0, 1, 2])

    def test_leakage_error_is_assertion_error(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        with pytest.raises(AssertionError):
            nla.assert_preprocessing_fit(bundle.validation_select.indices)

    def test_error_message_contains_leaked_row_ids(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        # Pass a definitely-out-of-partition index (synthetic frame row 999)
        with pytest.raises(LeakageError) as exc_info:
            nla.assert_preprocessing_fit([999999])
        assert "999999" in str(exc_info.value)

    def test_mixed_indices_fails_if_any_leak(
        self, nla_and_bundle: tuple[NoLeakageAssertion, SplitBundle]
    ) -> None:
        nla, bundle = nla_and_bundle
        # Mix one valid train_model row with one validation row.
        good_row = int(bundle.train_model.indices[0])
        bad_row = int(bundle.validation_calibration_threshold.indices[0])
        with pytest.raises(LeakageError, match="preprocessing_fit"):
            nla.assert_preprocessing_fit([good_row, bad_row])


# ---------------------------------------------------------------------------
# SplitIndices helpers
# ---------------------------------------------------------------------------


class TestSplitIndices:
    def test_len(self) -> None:
        si = SplitIndices(name="test", indices=np.array([0, 1, 2], dtype=np.int64))
        assert len(si) == 3

    def test_row_ids_alias(self) -> None:
        idx = np.array([5, 10, 15], dtype=np.int64)
        si = SplitIndices(name="train_model", indices=idx)
        np.testing.assert_array_equal(si.row_ids, idx)


# ---------------------------------------------------------------------------
# Diagnostics — compute_train_split_diagnostics
# ---------------------------------------------------------------------------


class TestComputeTrainSplitDiagnostics:
    def test_returns_three_split_counts(self) -> None:
        frame = _make_frame(n=300, n_rare=30)
        bundle = generate_splits(frame, config=_make_split_config())
        report = compute_train_split_diagnostics(
            bundle, frame, emit_warnings=False
        )
        assert len(report.split_counts) == 3
        names = [sc.split_name for sc in report.split_counts]
        assert "train_model" in names
        assert "validation_select" in names
        assert "validation_calibration_threshold" in names

    def test_total_counts_sum_to_frame_size(self) -> None:
        frame = _make_frame(n=300, n_rare=30)
        bundle = generate_splits(frame, config=_make_split_config())
        report = compute_train_split_diagnostics(
            bundle, frame, emit_warnings=False
        )
        total = sum(sc.n_total for sc in report.split_counts)
        assert total == frame.n_samples

    def test_normal_plus_attack_equals_total(self) -> None:
        frame = _make_frame(n=300, n_rare=30)
        bundle = generate_splits(frame, config=_make_split_config())
        report = compute_train_split_diagnostics(
            bundle, frame, emit_warnings=False
        )
        for sc in report.split_counts:
            assert sc.n_normal + sc.n_attack == sc.n_total

    def test_by_class_non_empty(self) -> None:
        frame = _make_frame(n=300, n_rare=30, dataset="nsl_kdd")
        bundle = generate_splits(frame, config=_make_split_config())
        report = compute_train_split_diagnostics(
            bundle, frame, class_col="attack_family", emit_warnings=False
        )
        for sc in report.split_counts:
            assert len(sc.by_class) > 0


# ---------------------------------------------------------------------------
# Diagnostics — rare warning levels
# ---------------------------------------------------------------------------


class TestRareWarningLevels:
    def test_validation_rare_warn_emitted_when_below_threshold(self) -> None:
        """If a validation split has < 10 rare samples, a UserWarning is emitted."""
        # n_rare=0 guarantees validation partitions have 0 rare samples.
        frame = _make_frame(n=300, n_rare=0)
        bundle = generate_splits(frame, config=_make_split_config())
        with pytest.warns(UserWarning, match="rare-class"):
            compute_train_split_diagnostics(bundle, frame, emit_warnings=True)

    def test_validation_rare_no_warn_when_above_threshold(self) -> None:
        """If rare count is >= 10 in all validation splits, no warning."""
        # n=5000, n_rare=500 → both 10% validation splits get ~50 rare samples.
        frame = _make_frame(n=5000, n_rare=500)
        bundle = generate_splits(frame, config=_make_split_config())
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Should not raise
            report = compute_train_split_diagnostics(
                bundle, frame, emit_warnings=True
            )
        assert report.warnings == []

    def test_validation_rare_warning_recorded_in_report(self) -> None:
        frame = _make_frame(n=300, n_rare=0)
        bundle = generate_splits(frame, config=_make_split_config())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            report = compute_train_split_diagnostics(
                bundle, frame, emit_warnings=True
            )
        assert len(report.warnings) > 0

    def test_validation_rare_warn_threshold_constant(self) -> None:
        assert VALIDATION_RARE_WARN_THRESHOLD == 10

    def test_test_rare_below_threshold_produces_note(self) -> None:
        """Test rare count < 30 → note only, no warning."""
        # n_rare=0: test frame has 0 rare samples.
        test_frame = _make_frame(n=100, n_rare=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Must not raise any warning.
            report = compute_test_diagnostics(test_frame, class_col="attack_family")
        assert len(report.notes) > 0
        assert report.warnings == []

    def test_test_rare_above_threshold_no_note(self) -> None:
        """Test rare count >= 30 → no note."""
        # 1000 rows with 100 rare → test split has 100 rare.
        test_frame = _make_frame(n=1000, n_rare=100)
        report = compute_test_diagnostics(test_frame, class_col="attack_family")
        assert report.notes == []

    def test_test_rare_note_threshold_constant(self) -> None:
        assert TEST_RARE_NOTE_THRESHOLD == 30


# ---------------------------------------------------------------------------
# Diagnostics — compute_test_diagnostics
# ---------------------------------------------------------------------------


class TestComputeTestDiagnostics:
    def test_returns_single_split_count(self) -> None:
        frame = _make_frame(n=200, n_rare=5)
        report = compute_test_diagnostics(frame)
        assert len(report.split_counts) == 1
        assert report.split_counts[0].split_name == "test"

    def test_counts_correct(self) -> None:
        frame = _make_frame(n=100, n_rare=5)
        report = compute_test_diagnostics(frame)
        sc = report.split_counts[0]
        assert sc.n_total == 100
        assert sc.n_normal + sc.n_attack == 100

    def test_no_warnings_emitted(self) -> None:
        """compute_test_diagnostics must never emit UserWarnings."""
        frame = _make_frame(n=50, n_rare=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            compute_test_diagnostics(frame)  # should not raise


# ---------------------------------------------------------------------------
# End-to-end: primary paired seeds all produce valid splits
# ---------------------------------------------------------------------------


class TestPrimaryPairedSeeds:
    @pytest.mark.parametrize("seed", [7, 21, 42])
    def test_primary_seed_produces_valid_split(self, seed: int) -> None:
        frame = _make_frame(n=300)
        cfg = _make_split_config(seed=seed)
        bundle = generate_splits(frame, config=cfg)

        total = (
            len(bundle.train_model)
            + len(bundle.validation_select)
            + len(bundle.validation_calibration_threshold)
        )
        assert total == frame.n_samples
        assert bundle.seed == seed

        # No overlap
        tm = set(bundle.train_model.indices.tolist())
        vs = set(bundle.validation_select.indices.tolist())
        vc = set(bundle.validation_calibration_threshold.indices.tolist())
        assert not (tm & vs)
        assert not (tm & vc)
        assert not (vs & vc)

    @pytest.mark.parametrize("seed", [13, 31])
    def test_extra_classical_seed_produces_valid_split(self, seed: int) -> None:
        frame = _make_frame(n=300)
        cfg = _make_split_config(seed=seed)
        bundle = generate_splits(frame, config=cfg)

        total = (
            len(bundle.train_model)
            + len(bundle.validation_select)
            + len(bundle.validation_calibration_threshold)
        )
        assert total == frame.n_samples
