#!/usr/bin/env python3
"""Batch sweep entry point for NPZ bivariate TSC experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from biv_tsc.config.loader import load_default_config
from biv_tsc.data.loader import resolve_data_paths
from biv_tsc.evaluation.results import write_results_csv, write_results_json
from biv_tsc.models.aeon.registry import classifier_names
from biv_tsc.models.dl.registry import dl_model_names


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def default_python() -> str:
    if sys.executable:
        return sys.executable
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidate = Path(conda_prefix) / "bin" / "python"
        if candidate.exists():
            return str(candidate)
    return sys.executable


def read_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_command(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("CMD: " + " ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        rc = proc.wait()
        log.write(f"\nEXIT_CODE: {rc}\n")
        return rc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model/channel/target sweeps.")
    parser.add_argument("--backend", required=True, choices=["aeon", "torch"])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--eval-config", type=Path, default=None)
    parser.add_argument("--models", default="all")
    parser.add_argument("--channels", default="bivariate")
    parser.add_argument("--targets", default="")
    parser.add_argument("--data", default="")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--python", default=default_python())
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--include-slow",
        action="store_true",
        help="Include aeon models disabled from all by default.",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--base-args", nargs=argparse.REMAINDER, default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_default_config(args.config)
    data_dir = args.data_dir or config.data.data_dir
    data_pattern = args.data or config.data.pattern
    paths = resolve_data_paths(data_dir, data_pattern)
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths and not args.data:
        paths = resolve_data_paths(data_dir, config.data.path)
    if not paths:
        raise SystemExit(f"No data matched {data_pattern!r} under {data_dir}")

    models = resolve_models(parse_csv(args.models), args.backend, args.include_slow)
    channels = parse_csv(args.channels)
    targets = parse_csv(args.targets) if args.targets else [config.data.target]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or Path("experiments/sweeps") / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    script_args = [
        args.python,
        "-m",
        "scripts.run_models",
        "--backend",
        args.backend,
        "--config",
        str(args.config),
    ]
    if args.eval_config is not None:
        script_args.extend(["--eval-config", str(args.eval_config)])
    base_args = [item for item in args.base_args if item != "--"]
    for model in models:
        for channel in channels:
            for target in targets:
                run_tag = f"{channel}_{model}_{target}"
                run_csv = out_dir / run_tag / "results.csv"
                cmd = [
                    *script_args,
                    "--model",
                    model,
                    "--channel",
                    channel,
                    "--target",
                    target,
                    "--data",
                    data_pattern,
                    "--data-dir",
                    str(data_dir),
                    "--save-csv",
                    str(run_csv),
                ]
                if args.folds is not None:
                    cmd.extend(["--folds", str(args.folds)])
                if args.seed is not None:
                    cmd.extend(["--seed", str(args.seed)])
                if args.n_jobs is not None:
                    cmd.extend(["--n-jobs", str(args.n_jobs)])
                if args.limit is not None:
                    cmd.extend(["--limit", str(args.limit)])
                cmd.extend(base_args)

                print(f"\n=== {run_tag} ===", flush=True)
                rc = run_command(cmd, out_dir / run_tag / "run.log")
                if rc != 0:
                    failure = {"model": model, "channel": channel, "target": target, "exit_code": rc}
                    failures.append(failure)
                    if not args.continue_on_error:
                        raise RuntimeError(f"sweep item failed: {failure}")
                    continue
                rows.extend(read_rows(run_csv))

    if rows:
        write_results_csv(rows, out_dir / "summary.csv")
        write_results_json(rows, out_dir / "summary.json")
    (out_dir / "sweep_meta.json").write_text(
        json.dumps(
            {
                "models": models,
                "channels": channels,
                "targets": targets,
                "data": data_pattern,
                "data_dir": str(data_dir),
                "n_datasets": len(paths),
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nsweep done: {out_dir}")


def resolve_models(models: list[str], backend: str, include_slow: bool = False) -> list[str]:
    available = classifier_names(include_disabled=True) if backend == "aeon" else dl_model_names()
    if models == ["all"]:
        if backend == "aeon":
            return classifier_names(include_disabled=include_slow)
        return available
    invalid = sorted(set(models) - set(available))
    if invalid:
        raise SystemExit(f"models not available for backend {backend!r}: {invalid}")
    return models


if __name__ == "__main__":
    main()
