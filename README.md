# IDS Quantum


## Phase-based workflow

Work proceeds in **phases** (0–11). Each phase corresponds to a narrow slice of the pipeline: data and schema checks, preprocessing and encoder training, linear baselines, cross-fitting, landmarks, classical heads, QLSH pilots and mains, ablations, VQC variants, final test-only evaluation, and reporting.

- **Configuration**: YAML under `configs/` defines preprocessing, splits, encoder, calibration, gates, landmarks, classical and quantum components, costs, artifacts, and runtime. Experiment bundles live in `configs/experiments/`.
- **Execution**: Use `scripts/run_phase.py` to run a named phase. Resolved configs are written to `runs/{run_id}/resolved_config.yaml` per project contract.
- **Library code**: Importable package `idsq` under `src/idsq/`.
- **Tests**: `pytest` from repository root.

## Quick start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e .
pytest tests/test_repo_structure.py
```

## Running phases with the CLI

### Single phase

```bash
python scripts/run_phase.py \
    --phase phase5_classical \
    --config configs/experiments/phase5_classical.yaml \
    --run-id run_001 \
    --dataset nsl_kdd \
    --seed 42 \
    --dev
```

**Flags:**

| Flag | Required | Description |
|------|----------|-------------|
| `--phase PHASE` | yes | Phase identifier (see table below) |
| `--config PATH` | no | Experiment YAML override under `configs/experiments/` or absolute |
| `--run-id RUN_ID` | no | Run directory name under `runs/`; auto-generated if omitted |
| `--runs-dir DIR` | no | Override the `runs/` root (useful in tests) |
| `--dataset DATASET` | no | `nsl_kdd` or `unsw_nb15` |
| `--seed INT` | no | Integer random seed |
| `--dev` / `--release` | no | Mode (default: `--dev`); release mode fails hard on missing data |

### Phase identifier table

| Phase | Identifier | Description |
|-------|-----------|-------------|
| 0 | `phase0_smoke` | Repository structure + config smoke (runs pytest subset) |
| 1 | `phase1_data_encoder` | Preprocessing + q=4 encoder training |
| 2 | `phase2_linear` | Linear-only baseline (FrozenLinearIDS) |
| 3 | `phase3_crossfit` | OOF cross-fit margins |
| 4 | `phase4_landmarks` | Landmark selection |
| 5 | `phase5_classical` | Classical correction heads + gated fusion |
| 6 | `phase6_qlsh_pilot` | QLSH pilot (M/shot/strategy sweep) |
| 7 | `phase7_qlsh_main` | QLSH main (M=256, fidelity-ZZ) |
| 8 | `phase8_ablations` | Ablation study |
| 9 | `phase9_vqc` | VQC correction heads |
| 10 | `phase10_final_test` | Final test-set evaluation (FROZEN) |
| 11 | `phase11_reporting` | Reporting (tables + figures) |

> **Note:** Phases 1–11 require real NSL-KDD / UNSW-NB15 datasets placed under `data/raw/` and invoked via the Python API.  In `--dev` mode they print an informative message and exit with code 2.

### Running a sequence of phases

```bash
python scripts/run_experiment.py \
    --phase phase1_data_encoder \
    --phase phase2_linear \
    --phase phase5_classical \
    --config configs/experiments/phase5_classical.yaml \
    --run-id run_full_001 \
    --dataset nsl_kdd \
    --seed 42
```

All phases share the same `--run-id` so their artifacts land under the same `runs/{run_id}/` directory.

### Verifying a completed run

```bash
python scripts/verify_run.py --run-id run_001
# or point to an absolute path:
python scripts/verify_run.py --run-root /path/to/runs/run_001
# fail if any subdirectory is missing:
python scripts/verify_run.py --run-id run_001 --strict
```

`verify_run.py` checks:
- `resolved_config.yaml` and `metadata.json` are present
- All required run subdirectories exist (from `idsq.artifacts.layout.RUN_SUBDIRECTORIES`)
- Metadata fields include `run_id`, `created_at_utc`, `resolved_config_hash`, etc.

Exit codes: `0` = pass, `1` = critical failure, `2` = incomplete (non-strict).

## Running the test suite

```bash
# Full suite
pytest

# Smoke tests only (no real datasets needed)
pytest tests/test_smoke_classical.py tests/test_smoke_qlsh.py -v

# Phase 0 via CLI (runs test_repo_structure + test_config)
python scripts/run_phase.py --phase phase0_smoke
```

## Data layout

Raw datasets are expected under `data/raw/` (see `data/manifest.yaml` and `data/README.md`). Do not commit large corpora; use manifests and hashes per protocol.
