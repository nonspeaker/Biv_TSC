#!/usr/bin/env python3
"""Run non-reusable method workflows."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run method-specific workflows.")
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    raise SystemExit(f"Method workflow is not implemented yet: {args.method}")


if __name__ == "__main__":
    main()

