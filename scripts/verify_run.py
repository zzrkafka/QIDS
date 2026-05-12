"""Verify artifact completeness and freeze metadata for a finished run.

Usage::

    python scripts/verify_run.py --run-id my_run_001
    python scripts/verify_run.py --run-id my_run_001 --runs-dir /path/to/runs
    python scripts/verify_run.py --run-root /absolute/path/to/run

Exit codes:
    0 — all required artifacts present and metadata valid
    1 — critical artifacts missing or metadata invalid
    2 — directory tree is incomplete but non-critical (dirs only missing)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Artifacts that must exist for any completed run.
_REQUIRED_FILES: tuple[str, ...] = (
    "resolved_config.yaml",
    "metadata.json",
)

# Subdirectories that the run layout contract mandates.
_REQUIRED_SUBDIRS: tuple[str, ...] = (
    "data/split_indices",
    "data/split_diagnostics",
    "preprocessing",
    "embeddings",
    "models/encoder",
    "models/linear",
    "models/classical_heads",
    "models/residual_heads",
    "models/qlsh_classifiers",
    "calibrators",
    "thresholds",
    "gates",
    "landmarks",
    "quantum_cache_index",
    "diagnostics/encoder_saturation",
    "diagnostics/landmark",
    "diagnostics/kernel_concentration",
    "diagnostics/rectangular_features",
    "diagnostics/psd_repair",
    "diagnostics/vqc_exact_to_shot",
    "predictions",
    "metrics",
    "tables",
    "figures",
    "logs",
)

# Metadata fields that every run metadata.json must contain.
_REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "run_id",
    "created_at_utc",
    "resolved_config_hash",
    "release_mode",
    "python_version",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_run",
        description=(
            "Verify artifact completeness and freeze metadata for a "
            "completed IDS Quantum v3.1 run."
        ),
    )
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument(
        "--run-id",
        type=str,
        metavar="RUN_ID",
        help="Run identifier; resolved to {runs-dir}/{run_id}.",
    )
    location.add_argument(
        "--run-root",
        type=str,
        metavar="PATH",
        help="Absolute path to the run directory.",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Runs root directory (default: {repo_root}/runs).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Treat missing subdirectories as a fatal error (exit 1).",
    )
    return parser


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------


def _check_required_files(
    run_root: Path,
) -> tuple[list[str], list[str]]:
    """Return (present, missing) for required top-level files."""
    present: list[str] = []
    missing: list[str] = []
    for rel in _REQUIRED_FILES:
        if (run_root / rel).is_file():
            present.append(rel)
        else:
            missing.append(rel)
    return present, missing


def _check_subdirs(run_root: Path) -> tuple[list[str], list[str]]:
    """Return (present, missing) for required subdirectories."""
    present: list[str] = []
    missing: list[str] = []
    for rel in _REQUIRED_SUBDIRS:
        if (run_root / rel).is_dir():
            present.append(rel)
        else:
            missing.append(rel)
    return present, missing


def _check_metadata(run_root: Path) -> tuple[dict[str, Any], list[str]]:
    """Load metadata.json and return (payload, missing_keys)."""
    meta_path = run_root / "metadata.json"
    if not meta_path.is_file():
        return {}, list(_REQUIRED_METADATA_KEYS)
    try:
        payload: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, [f"<parse error: {exc}>"]
    missing = [k for k in _REQUIRED_METADATA_KEYS if k not in payload]
    return payload, missing


def _check_freeze(run_root: Path) -> dict[str, Any]:
    """Return a summary of frozen artifact counts by subdirectory."""
    summary: dict[str, Any] = {}
    for subdir in ("embeddings", "models", "predictions", "metrics"):
        d = run_root / subdir
        if d.is_dir():
            files = list(d.rglob("*"))
            summary[subdir] = len([f for f in files if f.is_file()])
    return summary


def verify_run(run_root: Path, *, strict: bool = False) -> int:
    """
    Run all checks against *run_root*.

    Returns 0 (OK), 1 (critical failure), or 2 (incomplete but non-fatal).
    Prints a structured report to stdout.
    """
    print(f"Verifying run: {run_root}")
    print()

    if not run_root.is_dir():
        print(f"  ERROR: run directory does not exist: {run_root}")
        return 1

    exit_code = 0

    # ---- Required files ----
    present_files, missing_files = _check_required_files(run_root)
    print(f"Required files ({len(present_files)}/{len(_REQUIRED_FILES)} present):")
    for rel in _REQUIRED_FILES:
        marker = "OK  " if rel not in missing_files else "MISS"
        print(f"  [{marker}] {rel}")
    if missing_files:
        print(f"  CRITICAL: missing required files: {missing_files}")
        exit_code = 1

    print()

    # ---- Metadata integrity ----
    meta, missing_keys = _check_metadata(run_root)
    print("Metadata (metadata.json):")
    if meta:
        for key in _REQUIRED_METADATA_KEYS:
            val = meta.get(key, "<MISSING>")
            print(f"  {key}: {val}")
    if missing_keys:
        print(f"  CRITICAL: missing metadata keys: {missing_keys}")
        exit_code = 1

    print()

    # ---- Run directory tree ----
    present_dirs, missing_dirs = _check_subdirs(run_root)
    pct = 100 * len(present_dirs) // len(_REQUIRED_SUBDIRS)
    print(f"Run subdirectories ({len(present_dirs)}/{len(_REQUIRED_SUBDIRS)} = {pct}%):")
    for rel in _REQUIRED_SUBDIRS:
        marker = "OK  " if rel not in missing_dirs else "MISS"
        print(f"  [{marker}] {rel}")
    if missing_dirs:
        severity = "ERROR" if strict else "WARN"
        print(f"  {severity}: {len(missing_dirs)} subdirectories not yet created.")
        if strict:
            exit_code = 1
        elif exit_code == 0:
            exit_code = 2

    print()

    # ---- Artifact inventory ----
    freeze = _check_freeze(run_root)
    if freeze:
        print("Artifact file counts (non-empty directories):")
        for subdir, count in sorted(freeze.items()):
            print(f"  {subdir}: {count} file(s)")
        print()

    # ---- Summary ----
    status_str = {0: "PASS", 1: "FAIL (critical)", 2: "INCOMPLETE"}.get(exit_code, "UNKNOWN")
    print(f"Verdict: {status_str}")
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.run_root:
        run_root = Path(args.run_root)
    else:
        if args.runs_dir:
            runs_dir = Path(args.runs_dir)
        else:
            try:
                from idsq.utils.paths import repo_root

                runs_dir = repo_root() / "runs"
            except Exception as exc:
                print(f"ERROR: could not locate repo root: {exc}", file=sys.stderr)
                return 1
        run_root = runs_dir / args.run_id

    return verify_run(run_root, strict=args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
