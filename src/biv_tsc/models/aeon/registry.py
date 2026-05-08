"""aeon classifier registry.

Add new aeon algorithms here, then select them from scripts with --classifier.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    description: str
    builder: Callable[[dict[str, Any], int, int], object]
    backend: str = "aeon"
    supported_inputs: frozenset[str] = frozenset({"bivariate", "vo", "il"})
    uses_tensorflow: bool = False
    enabled_by_default: bool = True


def _minirocket(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.convolution_based import MiniRocketClassifier

    return MiniRocketClassifier(
        n_kernels=int(params.get("n_kernels", 1000)),
        max_dilations_per_kernel=int(params.get("max_dilations_per_kernel", 32)),
        n_jobs=n_jobs,
        random_state=seed,
    )


def _rocket(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.convolution_based import RocketClassifier

    return RocketClassifier(
        n_kernels=int(params.get("n_kernels", 1000)),
        n_jobs=n_jobs,
        random_state=seed,
    )


def _knn_dtw(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    del seed
    from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

    return KNeighborsTimeSeriesClassifier(
        distance="dtw",
        n_neighbors=int(params.get("n_neighbors", 1)),
        n_jobs=n_jobs,
    )


def _knn_euclidean(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    del seed
    from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

    return KNeighborsTimeSeriesClassifier(
        distance="euclidean",
        n_neighbors=int(params.get("n_neighbors", 1)),
        n_jobs=n_jobs,
    )


def _pf(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.distance_based import ProximityForest

    return ProximityForest(
        n_trees=int(params.get("n_trees", 100)),
        n_splitters=int(params.get("n_splitters", 5)),
        max_depth=params.get("max_depth"),
        min_samples_split=int(params.get("min_samples_split", 2)),
        random_state=seed,
        n_jobs=n_jobs,
    )


def _summary(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.feature_based import SummaryClassifier

    return SummaryClassifier(
        summary_stats=params.get("summary_stats", "default"),
        n_jobs=n_jobs,
        random_state=seed,
    )


def _fresh_prince(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.feature_based import FreshPRINCEClassifier

    return FreshPRINCEClassifier(
        default_fc_parameters=params.get("default_fc_parameters", "comprehensive"),
        n_estimators=int(params.get("n_estimators", 200)),
        pca_solver=params.get("pca_solver", "auto"),
        verbose=int(params.get("verbose", 0)),
        n_jobs=n_jobs,
        chunksize=params.get("chunksize"),
        random_state=seed,
    )


def _drcif(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.interval_based import DrCIFClassifier

    return DrCIFClassifier(
        n_estimators=int(params.get("n_estimators", 200)),
        n_intervals=params.get("n_intervals", [4, "sqrt-div"]),
        min_interval_length=int(params.get("min_interval_length", 3)),
        max_interval_length=params.get("max_interval_length", 0.5),
        att_subsample_size=int(params.get("att_subsample_size", 10)),
        time_limit_in_minutes=params.get("time_limit_in_minutes"),
        contract_max_n_estimators=int(params.get("contract_max_n_estimators", 500)),
        use_pycatch22=bool(params.get("use_pycatch22", False)),
        random_state=seed,
        n_jobs=n_jobs,
    )


def _tsf(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.interval_based import TimeSeriesForestClassifier

    return TimeSeriesForestClassifier(
        n_estimators=int(params.get("n_estimators", 200)),
        n_intervals=params.get("n_intervals", "sqrt"),
        random_state=seed,
        n_jobs=n_jobs,
    )


def _rstsf(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.interval_based import RSTSF

    return RSTSF(
        n_estimators=int(params.get("n_estimators", 200)),
        n_intervals=int(params.get("n_intervals", 50)),
        min_interval_length=int(params.get("min_interval_length", 3)),
        random_state=seed,
        n_jobs=n_jobs,
    )


def _boss(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.dictionary_based import BOSSEnsemble

    return BOSSEnsemble(
        threshold=float(params.get("threshold", 0.92)),
        max_ensemble_size=int(params.get("max_ensemble_size", 500)),
        max_win_len_prop=float(params.get("max_win_len_prop", 1)),
        min_window=int(params.get("min_window", 10)),
        feature_selection=params.get("feature_selection", "none"),
        use_boss_distance=bool(params.get("use_boss_distance", True)),
        alphabet_size=int(params.get("alphabet_size", 4)),
        n_jobs=n_jobs,
        random_state=seed,
    )


def _weasel_d(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.dictionary_based import WEASEL_V2

    return WEASEL_V2(
        min_window=int(params.get("min_window", 4)),
        norm_options=tuple(params.get("norm_options", [False])),
        word_lengths=tuple(params.get("word_lengths", [7, 8])),
        use_first_differences=tuple(params.get("use_first_differences", [True, False])),
        feature_selection=params.get("feature_selection", "chi2_top_k"),
        max_feature_count=int(params.get("max_feature_count", 30000)),
        class_weight=params.get("class_weight"),
        n_jobs=n_jobs,
        random_state=seed,
    )


def _hc2(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.hybrid import HIVECOTEV2

    return HIVECOTEV2(
        stc_params=params.get("stc_params"),
        drcif_params=params.get("drcif_params"),
        arsenal_params=params.get("arsenal_params"),
        tde_params=params.get("tde_params"),
        time_limit_in_minutes=int(params.get("time_limit_in_minutes", 0)),
        save_component_probas=bool(params.get("save_component_probas", False)),
        verbose=int(params.get("verbose", 0)),
        random_state=seed,
        n_jobs=n_jobs,
    )


def _hydra_mr(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.convolution_based import MultiRocketHydraClassifier

    return MultiRocketHydraClassifier(
        n_kernels=int(params.get("n_kernels", 8)),
        n_groups=int(params.get("n_groups", 64)),
        class_weight=params.get("class_weight"),
        n_jobs=n_jobs,
        random_state=seed,
    )


def _aeon_fcn(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    del n_jobs
    from aeon.classification.deep_learning import FCNClassifier

    return FCNClassifier(
        n_layers=int(params.get("n_layers", 3)),
        n_filters=params.get("n_filters"),
        kernel_size=params.get("kernel_size"),
        n_epochs=int(params.get("n_epochs", 200)),
        batch_size=int(params.get("batch_size", 16)),
        verbose=bool(params.get("verbose", False)),
        random_state=seed,
    )


def _aeon_inception(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    del n_jobs
    from aeon.classification.deep_learning import InceptionTimeClassifier

    return InceptionTimeClassifier(
        n_classifiers=int(params.get("n_classifiers", 1)),
        n_filters=int(params.get("n_filters", 32)),
        depth=int(params.get("depth", 6)),
        kernel_size=int(params.get("kernel_size", 40)),
        n_epochs=int(params.get("n_epochs", 200)),
        batch_size=int(params.get("batch_size", 64)),
        verbose=bool(params.get("verbose", False)),
        random_state=seed,
    )


def _aeon_resnet(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    del n_jobs
    from aeon.classification.deep_learning import ResNetClassifier

    return ResNetClassifier(
        n_residual_blocks=int(params.get("n_residual_blocks", 3)),
        n_filters=params.get("n_filters"),
        kernel_size=params.get("kernel_size"),
        n_epochs=int(params.get("n_epochs", 200)),
        batch_size=int(params.get("batch_size", 64)),
        verbose=bool(params.get("verbose", False)),
        random_state=seed,
    )


def _aeon_mlp(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    del n_jobs
    from aeon.classification.deep_learning import MLPClassifier

    return MLPClassifier(
        n_layers=int(params.get("n_layers", 3)),
        n_units=int(params.get("n_units", 500)),
        dropout_rate=params.get("dropout_rate"),
        dropout_last=params.get("dropout_last"),
        n_epochs=int(params.get("n_epochs", 200)),
        batch_size=int(params.get("batch_size", 16)),
        verbose=bool(params.get("verbose", False)),
        random_state=seed,
    )


def _rdst(params: dict[str, Any], seed: int, n_jobs: int) -> object:
    from aeon.classification.shapelet_based import RDSTClassifier

    return RDSTClassifier(
        max_shapelets=int(params.get("max_shapelets", 10000)),
        shapelet_lengths=params.get("shapelet_lengths"),
        proba_normalization=float(params.get("proba_normalization", 0.8)),
        threshold_percentiles=params.get("threshold_percentiles"),
        alpha_similarity=float(params.get("alpha_similarity", 0.5)),
        use_prime_dilations=bool(params.get("use_prime_dilations", False)),
        estimator=params.get("estimator"),
        save_transformed_data=bool(params.get("save_transformed_data", False)),
        class_weight=params.get("class_weight"),
        n_jobs=n_jobs,
        random_state=seed,
    )


ALGORITHMS: dict[str, AlgorithmSpec] = {
    "minirocket": AlgorithmSpec("minirocket", "MiniROCKET 卷积特征分类器", _minirocket),
    "rocket": AlgorithmSpec("rocket", "ROCKET 卷积特征分类器", _rocket),
    "knn_dtw": AlgorithmSpec("knn_dtw", "基于 DTW 距离的 KNN", _knn_dtw),
    "knn_euclidean": AlgorithmSpec("knn_euclidean", "基于欧氏距离的 KNN", _knn_euclidean),
    "pf": AlgorithmSpec(
        "pf",
        "Proximity Forest 分类器",
        _pf,
        enabled_by_default=False,
    ),
    "summary": AlgorithmSpec("summary", "统计摘要特征分类器", _summary),
    "fresh_prince": AlgorithmSpec(
        "fresh_prince",
        "FreshPRINCE 特征分类器",
        _fresh_prince,
    ),
    "drcif": AlgorithmSpec(
        "drcif",
        "DrCIF 多表示间隔森林分类器",
        _drcif,
        enabled_by_default=False,
    ),
    "tsf": AlgorithmSpec("tsf", "Time Series Forest 分类器", _tsf),
    "rstsf": AlgorithmSpec("rstsf", "Random Supervised Time Series Forest 分类器", _rstsf),
    "boss": AlgorithmSpec(
        "boss",
        "BOSS 字典集成分类器",
        _boss,
        supported_inputs=frozenset({"vo", "il"}),
        enabled_by_default=False,
    ),
    "weasel_d": AlgorithmSpec(
        "weasel_d",
        "WEASEL-D / WEASEL 2.0 随机扩张字典分类器",
        _weasel_d,
        supported_inputs=frozenset({"vo", "il"}),
        enabled_by_default=False,
    ),
    "hc2": AlgorithmSpec(
        "hc2",
        "HIVE-COTE v2 混合集成分类器",
        _hc2,
        enabled_by_default=False,
    ),
    "hydra_mr": AlgorithmSpec(
        "hydra_mr",
        "MultiRocket-Hydra 卷积特征分类器",
        _hydra_mr,
    ),
    "inceptiont": AlgorithmSpec(
        "inceptiont",
        "aeon TensorFlow/Keras InceptionTime 分类器",
        _aeon_inception,
        uses_tensorflow=True,
    ),
    "rdst": AlgorithmSpec("rdst", "Random Dilated Shapelet Transform 分类器", _rdst),
    "aeon_fcn": AlgorithmSpec(
        "aeon_fcn",
        "aeon TensorFlow/Keras FCN 分类器",
        _aeon_fcn,
        uses_tensorflow=True,
    ),
    "aeon_inception": AlgorithmSpec(
        "aeon_inception",
        "aeon TensorFlow/Keras InceptionTime 分类器",
        _aeon_inception,
        uses_tensorflow=True,
    ),
    "aeon_resnet": AlgorithmSpec(
        "aeon_resnet",
        "aeon TensorFlow/Keras ResNet 分类器",
        _aeon_resnet,
        uses_tensorflow=True,
    ),
    "aeon_mlp": AlgorithmSpec(
        "aeon_mlp",
        "aeon TensorFlow/Keras MLP 分类器",
        _aeon_mlp,
        uses_tensorflow=True,
    ),
}


def classifier_names(include_disabled: bool = True) -> list[str]:
    if include_disabled:
        return sorted(ALGORITHMS)
    return sorted(
        name for name, spec in ALGORITHMS.items() if spec.enabled_by_default
    )


def build_classifier(
    name: str,
    params: dict[str, Any] | None = None,
    seed: int = 42,
    n_jobs: int = 1,
) -> object:
    try:
        spec = ALGORITHMS[name]
    except KeyError as exc:
        known = ", ".join(classifier_names())
        raise KeyError(f"unknown classifier {name!r}; available: {known}") from exc
    return spec.builder(params or {}, seed, n_jobs)


def uses_tensorflow(name: str) -> bool:
    try:
        return ALGORITHMS[name].uses_tensorflow
    except KeyError as exc:
        known = ", ".join(classifier_names())
        raise KeyError(f"unknown classifier {name!r}; available: {known}") from exc
