# biv-tsc

双变量时间序列分类实验项目。默认读取 NPZ 数据，统一运行 aeon 模型和自研 PyTorch 模型。

## 安装

```bash
conda create -n aeon_tsc python=3.10
conda activate aeon_tsc
pip install -e .
```

可选依赖：

```bash
pip install -e ".[aeon]" # aeon 深度学习和 SOTA 模型
pip install -e ".[dl]"   # PyTorch 模型
```

## 运行

aeon：

```bash
python -m scripts.run_models \
  --backend aeon \
  --model minirocket \
  --data all_operating/100ppc/noise_20pct.npz \
  --save-csv auto
```

PyTorch：

```bash
python -m scripts.run_models \
  --backend torch \
  --model fcn \
  --data all_operating/100ppc/noise_20pct.npz \
  --save-csv auto
```

查看模型：

```bash
python -m scripts.run_models --backend aeon --model all --list-models
python -m scripts.run_models --backend torch --model all --list-models
```

运行全部默认模型：

```bash
python -m scripts.run_models --backend aeon --model all --data all_operating/100ppc/noise_20pct.npz --save-csv auto
python -m scripts.run_models --backend torch --model all --data all_operating/100ppc/noise_20pct.npz --save-csv auto
```

`--list-models` 会显示模型支持的通道和是否默认参与 `--model all`。`default: no` 的 aeon 慢模型需要加 `--include-slow` 才会进入 `all`。

## 配置

默认配置：

```text
configs/default.yaml
```

模型参数：

```text
configs/aeon_models/<model>.yaml
configs/dl_models/<model>.yaml
```

评估方案：

```text
configs/evaluation/holdout_stratified.yaml
configs/evaluation/holdout_within_group.yaml
configs/evaluation/kfold_stratified.yaml
configs/evaluation/kfold_group.yaml
configs/evaluation/leave_one_group_out.yaml
```

示例：

```bash
python -m scripts.run_models \
  --backend aeon \
  --model minirocket \
  --data all_operating/100ppc/noise_20pct.npz \
  --eval-config configs/evaluation/kfold_stratified.yaml \
  --save-csv auto
```

`val_ratio: null` 表示不划分验证集；设为 `0.2` 时启用验证集。

## 数据

NPZ 至少包含：

```text
X
channels
class4_label_id
binary_label_id
```

`X` 通常是 `(样本数, 时间点数, 2)`，加载后转换为 `(样本数, 通道数, 时间点数)`。

默认通道：

```text
bivariate = iL_A + vo_V
vo        = vo_V
il        = iL_A
```

按工况划分时，需要 group 字段，例如：

```text
operating_type_id
```

## 输出

`--save-csv auto` 会生成：

```text
experiments/runs/<target>/<channel>/<model>/<data_slug>/<timestamp>/
├── results.csv
├── classification_report.txt
├── predictions.csv
└── summary.json
```

终端会打印数据形状、类别数量、划分统计、`accuracy`、`macro_f1`、`train_seconds`、`infer_seconds` 和 `total_seconds`。
