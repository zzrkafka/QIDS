"""Tests for quantum Fidelity-ZZ kernels and cache identity."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from idsq.quantum.cache import (
    CACHE_ARRAY_KEY,
    QuantumCacheMetadata,
    embedding_hash,
    load_quantum_cache,
    make_cache_key,
    read_quantum_cache_metadata,
    row_ids_hash,
    write_quantum_cache,
)
from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig, qiskit_version
from idsq.quantum.fidelity_kernel import FidelityKernelConfig, fidelity_kernel


def test_exact_self_similarity_diagonal_one_q4() -> None:
    embeddings = np.asarray(
        [
            [0.0, 0.25, 0.5, 0.75],
            [1.0, 0.5, 0.25, 0.0],
            [0.2, 0.4, 0.6, 0.8],
        ],
        dtype=np.float32,
    )

    kernel = fidelity_kernel(
        embeddings,
        config=FidelityKernelConfig(feature_map=FidelityZZFeatureMapConfig(n_qubits=4)),
    )

    assert kernel.dtype == np.float32
    np.testing.assert_allclose(np.diag(kernel), np.ones(3, dtype=np.float32))
    assert np.all((kernel >= 0.0) & (kernel <= 1.0))


def test_shot_compute_uncompute_values_in_unit_interval_q2() -> None:
    embeddings = np.asarray(
        [
            [0.0, 0.25],
            [0.5, 0.75],
        ],
        dtype=np.float32,
    )
    references = np.asarray(
        [
            [0.125, 0.375],
            [0.875, 0.625],
            [0.25, 0.25],
        ],
        dtype=np.float32,
    )

    z = fidelity_kernel(
        embeddings,
        references,
        config=FidelityKernelConfig(
            feature_map=FidelityZZFeatureMapConfig(n_qubits=2),
            backend="shot",
            shots=128,
            quantum_seed=7,
        ),
    )

    assert z.shape == (2, 3)
    assert z.dtype == np.float32
    assert np.all((z >= 0.0) & (z <= 1.0))


def test_rectangular_z_is_not_psd_repaired() -> None:
    embeddings = np.asarray([[0.0, 0.25], [0.5, 0.75]], dtype=np.float32)
    references = np.asarray(
        [[0.125, 0.375], [0.875, 0.625], [0.25, 0.25]],
        dtype=np.float32,
    )

    z = fidelity_kernel(
        embeddings,
        references,
        config=FidelityKernelConfig(feature_map=FidelityZZFeatureMapConfig(n_qubits=2)),
    )

    assert z.shape == (2, 3)
    assert not np.allclose(z[:, :2], z[:, :2].T)


def test_cache_key_changes_when_kernel_variant_changes() -> None:
    metadata = _metadata(kernel_variant="fidelity_zz", shots=1024)

    changed = replace(metadata, kernel_variant="fidelity_zz_v2")

    assert make_cache_key(metadata) != make_cache_key(changed)


def test_cache_key_changes_when_shots_changes() -> None:
    metadata = _metadata(kernel_variant="fidelity_zz", shots=1024)

    changed = replace(metadata, shots=2048)

    assert metadata.cache_key != changed.cache_key


def test_quantum_cache_metadata_round_trip(tmp_path: Path) -> None:
    metadata = _metadata(kernel_variant="fidelity_zz", shots=1024)
    kernel = np.asarray([[1.0, 0.25], [0.25, 1.0]], dtype=np.float32)
    path = tmp_path / "kernel_cache.npz"

    array_path, sidecar_path = write_quantum_cache(path, kernel, metadata)
    loaded = load_quantum_cache(array_path, metadata)
    sidecar = read_quantum_cache_metadata(sidecar_path)

    assert loaded is not None
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, kernel)
    assert sidecar["cache_key"] == metadata.cache_key
    assert sidecar["array_key"] == CACHE_ARRAY_KEY
    assert json.loads(sidecar_path.read_text(encoding="utf-8")) == sidecar
    assert load_quantum_cache(array_path, replace(metadata, shots=2048)) is None


def _metadata(*, kernel_variant: str, shots: int | None) -> QuantumCacheMetadata:
    embeddings = np.asarray([[0.0, 0.25, 0.5, 0.75], [1.0, 0.5, 0.25, 0.0]], dtype=np.float32)
    fmap = FidelityZZFeatureMapConfig()
    return QuantumCacheMetadata(
        dataset="toy",
        split="validation_select",
        row_ids_hash=row_ids_hash(["r0", "r1"]),
        embedding_hash=embedding_hash(embeddings),
        kernel_variant=kernel_variant,
        reference_strategy="ids_aware",
        M=2,
        feature_map=fmap.name,
        library_version=qiskit_version(),
        reps=fmap.reps,
        entanglement=fmap.entanglement,
        gamma=fmap.gamma,
        backend="shot" if shots is not None else "statevector",
        shots=shots,
        quantum_seed=11,
        transpiler_seed=13,
        angle_mapping=fmap.angle_mapping,
    )
