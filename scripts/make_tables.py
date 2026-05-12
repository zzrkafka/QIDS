"""Placeholder for table export from run artifacts (not implemented)."""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    argparse.ArgumentParser(description="Build publication tables (skeleton).").parse_args()
    print("make_tables.py: not implemented.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
