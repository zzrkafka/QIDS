"""Orchestrate a sequence of IDS Quantum v3.1 protocol phases.

Usage::

    # Run a single phase
    python scripts/run_experiment.py \\
        --phase phase1_data_encoder \\
        --config configs/experiments/phase1_data_encoder.yaml \\
        --run-id run_001 \\
        --dataset nsl_kdd \\
        --seed 42

    # Chain multiple phases under one run-id
    python scripts/run_experiment.py \\
        --phase phase1_data_encoder \\
        --phase phase2_linear \\
        --phase phase5_classical \\
        --config configs/experiments/phase5_classical.yaml \\
        --run-id run_001 \\
        --dataset nsl_kdd

The run-id is shared across all phases so that each phase's artifacts land
under ``runs/{run_id}/``.  Config resolution and metadata writing happen once
per phase via :mod:`scripts.run_phase`.
"""

from __future__ import annotations

import argparse
import sys

from run_phase import KNOWN_PHASES, build_parser as _phase_parser, main as run_phase_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_experiment",
        description="Orchestrate a sequence of IDS Quantum v3.1 protocol phases.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--phase",
        dest="phases",
        action="append",
        default=[],
        metavar="PHASE",
        help=(
            "Phase to run (repeatable).  Phases execute in the order given. "
            f"Known phases: {list(KNOWN_PHASES)}"
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to experiment YAML override (forwarded to each phase).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        metavar="RUN_ID",
        help="Shared run identifier for all phases.  Auto-generated if omitted.",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Override runs root directory (forwarded to each phase).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["nsl_kdd", "unsw_nb15", "cicids_2017"],
        metavar="DATASET",
        help="Dataset name forwarded to each phase.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="INT",
        help="Integer random seed forwarded to each phase.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--release",
        dest="mode",
        action="store_const",
        const="release",
        help="Release mode: fail hard on missing dataset hashes.",
    )
    mode_group.add_argument(
        "--dev",
        dest="mode",
        action="store_const",
        const="dev",
        help="Development mode (default).",
    )
    parser.set_defaults(mode="dev")
    return parser


def _build_phase_argv(
    phase: str,
    args: argparse.Namespace,
    run_id: str | None,
) -> list[str]:
    """Build the argv list for a single ``run_phase.main()`` call."""
    argv: list[str] = ["--phase", phase]
    if run_id is not None:
        argv += ["--run-id", run_id]
    if args.config is not None:
        argv += ["--config", args.config]
    if args.runs_dir is not None:
        argv += ["--runs-dir", args.runs_dir]
    if args.dataset is not None:
        argv += ["--dataset", args.dataset]
    if args.seed is not None:
        argv += ["--seed", str(args.seed)]
    argv += [f"--{args.mode}"]
    return argv


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.phases:
        parser.error("at least one --phase is required")

    # Generate a shared run-id once so all phases share the same run directory.
    run_id = args.run_id
    if run_id is None:
        import uuid

        first_phase = args.phases[0]
        run_id = f"{first_phase}_{uuid.uuid4().hex[:8]}"
        print(f"run_experiment: auto run_id={run_id!r}", file=sys.stderr)

    failed: list[str] = []
    for phase in args.phases:
        print(f"\n{'='*60}", file=sys.stderr)
        print(f"run_experiment: running {phase!r}", file=sys.stderr)
        print(f"{'='*60}", file=sys.stderr)
        phase_argv = _build_phase_argv(phase, args, run_id)
        code = run_phase_main(phase_argv)
        if code not in (0, 2):
            # Exit code 2 means "needs real dataset" — not a fatal error.
            failed.append(f"{phase} (exit={code})")
            if args.mode == "release":
                print(
                    f"run_experiment: ABORT — phase {phase!r} failed with exit {code} "
                    "(release mode)",
                    file=sys.stderr,
                )
                return code

    if failed:
        print(
            f"\nrun_experiment: {len(failed)} phase(s) returned non-zero: {failed}",
            file=sys.stderr,
        )
        return 1

    print(
        f"\nrun_experiment: all {len(args.phases)} phase(s) completed successfully.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
