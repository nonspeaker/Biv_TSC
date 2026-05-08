#!/usr/bin/env python3
"""Run reusable supervised aeon models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from biv_tsc.config.loader import deep_merge, load_yaml
from biv_tsc.config.schema import run_config_from_dict
from biv_tsc.data.loader import resolve_data_paths
from biv_tsc.evaluation.results import derive_run_dir, write_results_csv
from biv_tsc.models.aeon.registry import ALGORITHMS, classifier_names
from biv_tsc.models.aeon.pipeline import run_many as run_many_aeon
from biv_tsc.models.dl.registry import DL_MODELS, dl_model_names


def parse_json_params(value: str) -> dict[str, object]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("--model-params must be a JSON object")
    return parsed


def parse_args() -> argparse.Namespace:
    model_choices = classifier_names() + dl_model_names() + ["all"]
    parser = argparse.ArgumentParser(description="Run reusable supervised TSC models.")
    parser.add_argument("--backend", required=True, choices=["aeon", "torch"])
    parser.add_argument(
        "--model",
        required=True,
        choices=model_choices,
        help="Model tag, or all for every model in the selected backend.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--eval-config", type=Path, default=None)
    parser.add_argument(
        "--data",
        default=None,
        help="Data file or glob under --data-dir, for example nominal/100ppc/noise_00pct.npz.",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--channel", default=None, choices=["bivariate", "vo", "il"])
    parser.add_argument("--save-csv", default=None, help="auto, none, or a CSV path.")
    parser.add_argument("--model-config-dir", type=Path, default=Path("configs/aeon_models"))
    parser.add_argument("--dl-config-dir", type=Path, default=Path("configs/dl_models"))
    parser.add_argument("--model-params", type=parse_json_params, default=None)
    parser.add_argument("--resampling", choices=["holdout", "kfold", "leave_one_group_out"], default=None)
    parser.add_argument("--splitter", choices=["random", "stratified", "group", "within_group_stratified"], default=None)
    parser.add_argument("--train-ratio", type=float, default=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--group-key", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--include-slow",
        action="store_true",
        help="Include aeon models disabled from --model all by default.",
    )
    parser.add_argument("--list-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_models:
        if args.backend == "aeon":
            for name in classifier_names():
                spec = ALGORITHMS[name]
                channels = ", ".join(sorted(spec.supported_inputs))
                default = "yes" if spec.enabled_by_default else "no"
                print(f"{name}: {spec.description} [channels: {channels}; default: {default}]")
        else:
            for name in dl_model_names():
                spec = DL_MODELS[name]
                channels = ", ".join(sorted(spec.supported_inputs))
                print(f"{name}: {spec.description} [channels: {channels}]")
        return

    config = load_run_config(args.config, args.eval_config, args)
    data_dir = args.data_dir or config.data.data_dir
    data = args.data or config.data.pattern
    target = args.target or config.data.target
    channel = args.channel or config.data.channel_mode
    seed = args.seed if args.seed is not None else config.runtime.seed
    n_jobs = args.n_jobs if args.n_jobs is not None else config.runtime.n_jobs
    save_csv = args.save_csv if args.save_csv is not None else config.io.save_csv

    paths = resolve_data_paths(data_dir, data)
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths and args.data is None:
        paths = resolve_data_paths(data_dir, config.data.path)
    if not paths:
        raise SystemExit(f"No data matched {data!r} under {data_dir}")

    models = resolve_models(args.model, args.backend, include_slow=args.include_slow)
    validate_model_channels(models, args.backend, channel)
    out_dir, results_csv = resolve_output(
        save_csv=save_csv,
        paths=paths,
        data_dir=data_dir,
        output_root=config.io.output_root,
        channel=channel,
        model=args.model if len(models) == 1 else f"all_{args.backend}",
        target=target,
    )
    save_artifacts = results_csv is not None

    rows = []
    for model in models:
        model_out_dir = (
            out_dir / model
            if out_dir is not None and len(models) > 1
            else out_dir
        )
        if args.backend == "aeon":
            model_params = load_model_params(args.model_config_dir, model, args.model_params)
            rows.extend(
                run_many_aeon(
                    paths=paths,
                    data_dir=data_dir,
                    out_dir=model_out_dir,
                    target=target,
                    channel_mode=channel,
                    model=model,
                    model_params=model_params,
                    evaluation=config.evaluation,
                    seed=seed,
                    n_jobs=n_jobs,
                    save_artifacts=save_artifacts,
                    filter_pipeline=config.preprocess.filter_pipeline,
                    normalize=config.preprocess.normalize,
                )
            )
        else:
            from biv_tsc.models.dl.pipeline import run_many as run_many_dl

            model_config = load_model_params(args.dl_config_dir, model, args.model_params)
            rows.extend(
                run_many_dl(
                    paths=paths,
                    data_dir=data_dir,
                    out_dir=model_out_dir,
                    target=target,
                    channel_mode=channel,
                    model=model,
                    model_config=model_config,
                    evaluation=config.evaluation,
                    seed=seed,
                    n_jobs=n_jobs,
                    device=None,
                    save_artifacts=save_artifacts,
                    filter_pipeline=config.preprocess.filter_pipeline,
                    normalize=config.preprocess.normalize,
                )
            )

    if results_csv is not None:
        write_results_csv(rows, results_csv)
        print(f"wrote {results_csv}")


def load_run_config(config_path: Path, eval_config_path: Path | None, args: argparse.Namespace):
    raw = load_yaml(config_path)
    if eval_config_path is not None:
        raw = deep_merge(raw, load_yaml(eval_config_path))

    evaluation_override: dict[str, object] = {}
    splitter_override: dict[str, object] = {}
    if args.resampling is not None:
        evaluation_override["resampling"] = args.resampling
    if args.splitter is not None:
        splitter_override["type"] = args.splitter
    if args.train_ratio is not None:
        splitter_override["train_ratio"] = args.train_ratio
    if args.folds is not None:
        splitter_override["n_splits"] = args.folds
    if args.group_key is not None:
        splitter_override["group_key"] = args.group_key
    if splitter_override:
        evaluation_override["splitter"] = splitter_override
    if evaluation_override:
        raw = deep_merge(raw, {"evaluation": evaluation_override})

    return run_config_from_dict(raw)


def load_model_params(
    config_dir: Path,
    model: str,
    override: dict[str, object] | None,
) -> dict[str, object]:
    params = load_yaml(config_dir / f"{model}.yaml")
    if override:
        params.update(override)
    return params


def resolve_models(model: str, backend: str, include_slow: bool = False) -> list[str]:
    if backend == "aeon":
        if model == "all":
            return classifier_names(include_disabled=include_slow)
        if model in DL_MODELS:
            raise SystemExit(f"model {model!r} is not available for backend 'aeon'")
        return [model]
    if backend == "torch":
        if model == "all":
            return dl_model_names()
        if model in ALGORITHMS:
            raise SystemExit(f"model {model!r} is not available for backend 'torch'")
        return [model]
    raise SystemExit(f"unknown backend {backend!r}")


def validate_model_channels(models: list[str], backend: str, channel: str) -> None:
    specs = ALGORITHMS if backend == "aeon" else DL_MODELS
    unsupported = [
        f"{model} supports {', '.join(sorted(specs[model].supported_inputs))}"
        for model in models
        if channel not in specs[model].supported_inputs
    ]
    if unsupported:
        detail = "; ".join(unsupported)
        raise SystemExit(f"channel {channel!r} is not supported by selected model(s): {detail}")


def resolve_output(
    save_csv: str,
    paths: list[Path],
    data_dir: Path,
    output_root: Path,
    channel: str,
    model: str,
    target: str,
) -> tuple[Path | None, Path | None]:
    if save_csv in {"", "none", "false", "no"}:
        return None, None
    if save_csv == "auto":
        out_dir = derive_run_dir(
            paths=paths,
            data_dir=data_dir,
            channel=channel,
            model=model,
            target=target,
            root=output_root,
        )
        return out_dir, out_dir / "results.csv"

    csv_path = Path(save_csv)
    if csv_path.suffix.lower() != ".csv":
        csv_path = csv_path / "results.csv"
    return csv_path.parent, csv_path


if __name__ == "__main__":
    main()
