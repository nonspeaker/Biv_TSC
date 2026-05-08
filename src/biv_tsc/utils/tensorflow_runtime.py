"""TensorFlow runtime helpers."""

from __future__ import annotations

import os
import subprocess
import sys


def _gpu_dnn_preflight() -> tuple[bool, str]:
    code = """
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise SystemExit(0)
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass
with tf.device("/GPU:0"):
    x = tf.random.normal([2, 16, 4])
    layer = tf.keras.layers.Conv1D(8, 3, padding="same")
    y = layer(x)
    _ = y.numpy()
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    stderr = " ".join(completed.stderr.split())
    return completed.returncode == 0, stderr


def configure_and_print_tensorflow_device() -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        ok, error = _gpu_dnn_preflight()
        if not ok:
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            print(
                "tensorflow gpu preflight failed; falling back to cpu"
                + (f" ({error})" if error else "")
            )
    try:
        import tensorflow as tf
    except ImportError:
        print("tensorflow device: unavailable (tensorflow is not installed)")
        return

    tf_version = getattr(tf, "__version__", "unknown")
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        memory_growth = "enabled"
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                memory_growth = "already initialized"
        names = ", ".join(device.name for device in gpus)
        build_info = tf.sysconfig.get_build_info()
        cuda_version = build_info.get("cuda_version", "unknown")
        cudnn_version = build_info.get("cudnn_version", "unknown")
        print(
            "tensorflow device: gpu "
            f"(tensorflow={tf_version}, cuda={cuda_version}, "
            f"cudnn={cudnn_version}, memory_growth={memory_growth}, "
            f"devices={names})"
        )
    else:
        print(f"tensorflow device: cpu (tensorflow={tf_version}, gpu unavailable)")


def print_tensorflow_device() -> None:
    configure_and_print_tensorflow_device()
