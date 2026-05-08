#!/usr/bin/env python3
"""Optuna tuning entry point for aeon classifiers on NPZ datasets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.model_selection import cross_val_predict

from biv_tsc.config.loader import load_default_config, load_yaml
from biv_tsc.data.loader import load_dataset, resolve_data_paths
from biv_tsc.data.split import make_evaluation_plan, make_stratified_cv
from biv_tsc.evaluation.metrics import classification_summary
from biv_tsc.evaluation.results import write_json
from biv_tsc.models.aeon.registry import classifier_names
from biv_tsc.models.dl.registry import DL_MODELS, dl_model_names
from biv_tsc.models.registry import build_classifier
from biv_tsc.preprocess.pipeline import apply_preprocess

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune aeon or DL model hyper-parameters with Optuna.")
    parser.add_argument("--backend", required=True, choices=["aeon", "torch"])
    parser.add_argument("--model", required=True, choices=classifier_names() + dl_model_names())
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--optuna-config", type=Path, default=Path("configs/optuna.yaml"))
    parser.add_argument("--model-config-dir", type=Path, default=Path("configs/aeon_models"))
    parser.add_argument("--dl-config-dir", type=Path, default=Path("configs/dl_models"))
    parser.add_argument("--data", default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--channel", default=None, choices=["bivariate", "vo", "il"])
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--sampler", choices=["tpe", "random"], default=None)
    parser.add_argument("--metric", choices=["accuracy", "macro_f1", "weighted_f1"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--update-config", action="store_true")
    return parser.parse_args()


def sample_params(trial: Any, space: dict[str, Any]) -> dict[str, object]:
    params: dict[str, object] = {}
    for name, spec in space.items():
        if not isinstance(spec, dict):
            params[name] = spec
            continue
        kind = spec.get("type", "float")
        if kind == "int":
            params[name] = trial.suggest_int(
                name,
                int(spec["low"]),
                int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        elif kind == "float":
            params[name] = trial.suggest_float(
                name,
                float(spec["low"]),
                float(spec["high"]),
                step=spec.get("step"),
                log=bool(spec.get("log", False)),
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
        else:
            raise ValueError(f"unsupported search parameter type for {name}: {kind}")
    return params


def split_search_space(space: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if "model" in space or "train" in space:
        model_space = space.get("model", {})
        train_space = space.get("train", {})
        if not isinstance(model_space, dict) or not isinstance(train_space, dict):
            raise ValueError("nested search_space model/train entries must be mappings")
        return model_space, train_space
    return space, {}


def append_trial_row(path: Path, row: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(row)


def write_params_yaml(params: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if yaml is not None:
        path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    else:
        path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("optuna is required. Install with: pip install -e '.[tune]'") from exc

    config = load_default_config(args.config)
    optuna_config = load_yaml(args.optuna_config)
    data_dir = args.data_dir or config.data.data_dir
    data = args.data or config.data.path
    target = args.target or config.data.target
    channel = args.channel or config.data.channel_mode
    folds = args.folds or config.evaluation.splitter.n_splits
    seed = args.seed if args.seed is not None else config.runtime.seed
    n_jobs = args.n_jobs if args.n_jobs is not None else config.runtime.n_jobs

    paths = resolve_data_paths(data_dir, data)
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"No data matched {data!r} under {data_dir}")

    study_config = optuna_config.get("study", {})
    sampler_config = optuna_config.get("sampler", {})
    metric = args.metric or study_config.get("metric", "macro_f1")
    trials = args.trials or int(study_config.get("n_trials", 20))
    sampler_name = args.sampler or sampler_config.get("name", "tpe")
    search_space = optuna_config.get("search_space", {}).get(args.model, {})
    if not search_space:
        raise SystemExit(f"No search_space configured for model {args.model!r} in {args.optuna_config}")

    if args.backend == "aeon" and args.model in DL_MODELS:
        raise SystemExit(f"model {args.model!r} is not available for backend 'aeon'")
    if args.backend == "torch" and args.model in classifier_names():
        raise SystemExit(f"model {args.model!r} is not available for backend 'torch'")

    is_dl_model = args.backend == "torch"
    config_dir = args.dl_config_dir if is_dl_model else args.model_config_dir
    base_params = load_yaml(config_dir / f"{args.model}.yaml")
    out_dir = args.out_dir or Path("experiments/tuning") / args.backend / target / channel / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_csv = out_dir / "trials.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(["trial", metric, "seconds", "params", "dataset_scores"])

    def objective(trial: Any) -> float:
        model_space, train_space = split_search_space(search_space)
        sampled_model_params = sample_params(trial, model_space)
        sampled_train_params = sample_params(trial, train_space)
        if is_dl_model:
            params = {
                **{key: value for key, value in base_params.items() if key != "train"},
                **sampled_model_params,
                "train": {
                    **base_params.get("train", {}),
                    **sampled_train_params,
                },
            }
        else:
            params = {**base_params, **sampled_model_params}
        dataset_scores = []
        start = perf_counter()
        for path in paths:
            x, y, _ = load_dataset(path, target, channel)
            x = apply_preprocess(
                x,
                filter_pipeline=config.preprocess.filter_pipeline,
                normalize=config.preprocess.normalize,
            )
            if is_dl_model:
                from biv_tsc.models.dl.pipeline import predict_splits_dl, split_model_train_config
                from biv_tsc.models.dl.common import set_torch_threads

                set_torch_threads(n_jobs)
                model_params, train_config = split_model_train_config(
                    params,
                    seed=seed,
                    device=None,
                )
                plan = make_evaluation_plan(y, path, config.evaluation, seed)
                _, pred, _, _, _, _ = predict_splits_dl(
                    x=x,
                    y=y,
                    model=args.model,
                    model_params=model_params,
                    train_config=train_config,
                    plan=plan,
                    seed=seed,
                )
            else:
                cv = make_stratified_cv(
                    y,
                    n_splits=folds,
                    shuffle=config.evaluation.splitter.shuffle,
                    seed=seed,
                )
                clf = build_classifier(args.model, params, seed=seed, n_jobs=n_jobs)
                pred = cross_val_predict(clf, x, y, cv=cv, n_jobs=1)
            scores = classification_summary(y, pred)
            dataset_scores.append(float(scores[metric]))
        seconds = perf_counter() - start
        value = float(np.mean(dataset_scores))
        append_trial_row(
            trials_csv,
            [
                trial.number,
                f"{value:.6f}",
                f"{seconds:.3f}",
                json.dumps(params, sort_keys=True),
                json.dumps(dataset_scores),
            ],
        )
        return value

    sampler_seed = int(sampler_config.get("seed", seed))
    sampler = (
        optuna.samplers.RandomSampler(seed=sampler_seed)
        if sampler_name == "random"
        else optuna.samplers.TPESampler(seed=sampler_seed)
    )
    study = optuna.create_study(
        direction=str(study_config.get("direction", "maximize")),
        sampler=sampler,
        study_name=f"{args.model}_{channel}_{target}",
    )
    study.optimize(objective, n_trials=trials)

    best_params = {**base_params, **study.best_trial.params}
    if is_dl_model:
        model_space, train_space = split_search_space(search_space)
        best_model = {
            key: value
            for key, value in study.best_trial.params.items()
            if key in model_space
        }
        best_train = {
            key: value
            for key, value in study.best_trial.params.items()
            if key in train_space
        }
        best_params = {
            **{key: value for key, value in base_params.items() if key != "train"},
            **best_model,
            "train": {
                **base_params.get("train", {}),
                **best_train,
            },
        }
    payload = {
        "model": args.model,
        "target": target,
        "channel": channel,
        "metric": metric,
        "best_value": study.best_value,
        "best_trial": study.best_trial.number,
        "best_params": best_params,
        "paths": [str(path) for path in paths],
    }
    write_json(payload, out_dir / "best_params.json")
    if args.update_config:
        config_path = config_dir / f"{args.model}.yaml"
        write_params_yaml(best_params, config_path)
        print(f"updated configuration: {config_path}")
    print(f"best {metric}: {study.best_value:.4f}")
    print(f"saved tuning results: {out_dir}")


if __name__ == "__main__":
    main()
