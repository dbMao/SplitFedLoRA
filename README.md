# SplitFedLoRA

SplitFedLoRA 是一个用于研究**异构联邦环境下 Split Learning + LoRA** 的实验框架。

它把一条 Transformer 模型按层切开：客户端只持有前若干层，服务器持有剩余层和分类头；客户端之间通过 FedAvg 聚合可训练参数，服务器通过激活值拼接的方式共享计算。项目内置了一套**三阶段机制诊断**（本地训练前 / 聚合前 / 聚合后），用来观察异构强度如何影响：

- 客户端中间表示的分布差异；
- 服务器侧 LoRA 梯度的方向一致性；
- FedAvg 对表示差异和梯度冲突的修复效果；
- 最终训练损失。

整个实验完全由 YAML 配置驱动，支持单次实验、跨异构强度的对照实验、跨随机种子的统计汇总以及论文式图表输出。

---

## 1. 核心概念

### Split Learning

在普通联邦学习中，客户端上传完整模型参数；在 Split Learning 中，模型被切成两段：

```text
Client:  x -> Input Projection -> Transformer Blocks (前 split_layer 层)
                    |
                    | 中间表示 hidden_states [B, L, D]
                    v
Server:  Transformer Blocks (剩余层) -> Mean Pooling -> Classifier -> logits
```

客户端无法看到服务器的后半段模型，服务器也拿不到原始数据。中间表示在切分点传输，梯度从切分点反向传回客户端。

### LoRA

每个 Transformer Block 只训练注意力中 **Q / V 投影**上的低秩适配器：

```text
y = x W^T + b + (alpha / rank) * x A^T B^T
```

原始权重保持冻结，因此通信和聚合的参数量远小于全参数模型。

### 激活值拼接式多客户端训练

一个全局训练步骤中：

1. 每个仍有数据的客户端各自计算一个 batch 的中间表示；
2. 所有客户端的中间表示沿 batch 维拼接；
3. 共享服务器对拼接后的激活值只做一次前向/反向；
4. 把服务器产生的切分点梯度按客户端 batch 大小拆回去；
5. 各客户端分别反向传播并更新，服务器只更新一次。

这样做保证服务器每步看到的分布与真实全局 batch 一致，同时避免为每个客户端重复执行服务器计算。

### 三阶段诊断

每个 Round 在三个时刻采集诊断快照，全部在**固定 Probe Dataset**上完成，不更新任何参数：

| 阶段 | 含义 |
| --- | --- |
| `round_start` | 本轮本地训练开始前 |
| `pre_aggregation` | 本地训练结束、FedAvg 之前 |
| `post_aggregation` | FedAvg 广播之后 |

三种快照可以比较出：

- `local_training_change = pre_aggregation - round_start`：本地训练造成了什么变化；
- `aggregation_change = post_aggregation - pre_aggregation`：FedAvg 修复了什么。

---

## 2. 目录结构

```text
SplitFedLoRA/
├── configs/                    # 实验配置
│   ├── cpu_train.yaml          # CPU 参考实验配置
│   ├── gpu_train.yaml          # GPU 正式训练配置
│   └── smoke_test.yaml         # 快速冒烟实验配置
├── data/                       # 合成数据与联邦数据划分
├── models/                     # Split 模型、Transformer、LoRA
├── algorithms/                 # 训练、聚合、SplitFed Round
├── diagnostics/                # 表示 / 梯度 / 聚合前后诊断
├── experiments/                # 实验执行、汇总与可视化
├── metrics/                    # 收敛判定等指标模块
├── utils/                      # 配置、设备、日志、种子
├── tests/                      # pytest 测试
├── outputs/                    # 运行产物（gitignore）
├── main.py                     # 入口占位（当前为空）
├── requirements.txt
└── README.md
```

### `configs/`

所有实验参数都写在 YAML 中，`utils/config.py` 负责加载并做严格合法性检查。

| 文件 | 用途 |
| --- | --- |
| `cpu_train.yaml` | CPU 参考实验：3 客户端、hidden 128 / 4 层、5 轮 |
| `smoke_test.yaml` | 快速端到端冒烟实验，`run_smoke_test.py` 默认读取 |
| `gpu_train.yaml` | 大模型、10 客户端、50 轮，正式 GPU 训练使用 |

主要配置段：

- `experiment`：实验名、随机种子、异构实验使用的种子列表；
- `runtime`：设备（`cpu`/`cuda`/`auto`）、CPU 线程数、混合精度、提前停止条件；
- `data`：客户端数、样本数、输入维度、序列长度、类别数、异构强度及实验档位、噪声；
- `model`：隐藏维度、头数、层数、FFN 中间维度、切分层位置、dropout；
- `lora`：秩、缩放系数、dropout；
- `training`：轮数、batch、每客户端最大 batch 数、优化器、学习率、权重衰减、betas；
- `aggregation`：聚合方法与间隔；
- `diagnostics`：诊断开关、Probe batch 与采样上限；
- `output`：输出根目录与 checkpoint 策略。

> 说明：单次执行器读取 `data`、`model`、`lora`、`training` 中的优化器参数和 `runtime.threads`；异构 CLI 还读取 `experiment.seeds`、`data.heterogeneity_levels`、`training.max_batches_per_client`、`diagnostics.probe_batch_size` 与 `diagnostics.enabled`。`aggregation.interval` 和 `output` 目前主要参与校验，或在停止条件中使用。

### `data/`

| 文件 | 作用 |
| --- | --- |
| `synthetic.py` | 生成类别原型、客户端偏移、位置模式和带噪声样本 |
| `partition.py` | 按配置为每个客户端构建训练集和固定 Probe 集 |
| `dataset.py` | `SequenceClassificationDataset` 与可复现的 DataLoader |

数据是**完全合成的**，不需要下载数据集。异构性由 `data.heterogeneity` 控制：

- `0`：所有客户端共享同样的特征分布；
- `1`：每个客户端拥有完整的特征偏移。

每个客户端会被分配：

- 一个均衡采样的训练集（`train_samples_per_client`）；
- 一个独立随机种子生成的固定 Probe 集（`probe_samples_per_client`），永不参与训练，只用于诊断。

### `models/`

| 文件 | 作用 |
| --- | --- |
| `transformer_block.py` | Pre-LN Transformer Encoder Block；自注意力的 Q/V 换成 LoRA，K/O/FFN 冻结 |
| `lora.py` | `LoRALinear`：冻结基础线性层，只训练低秩 `A/B` |
| `client.py` | 输入投影 + 客户端侧若干 Transformer Block |
| `server.py` | 服务器侧剩余 Transformer Block + 均值池化 + 分类头 |
| `factory.py` | 按 `split_layer` 切分模型；深拷贝出多个独立客户端，共享一个服务器 |

需要注意的实现细节：

- 每个客户端模型参数存储独立，但初始值完全相同；
- 服务器只有一份，被所有客户端共享；
- 当前实现中，客户端输入投影、服务器分类头也是可训练参数；诊断中的梯度只针对**服务器 LoRA 参数**；
- `split_layer` 必须满足 `1 <= split_layer < num_layers`。

### `algorithms/`

| 文件 | 作用 |
| --- | --- |
| `split_learning.py` | 单客户端 Split Learning 步骤；多客户端激活值拼接步骤 |
| `federated_split.py` | 一个本地训练 Round 的循环（多客户端同步取 batch） |
| `aggregation.py` | 按样本数加权的 FedAvg，聚合后广播给所有客户端 |
| `splitfed.py` | 编排一个完整 Round：诊断 → 本地训练 → 诊断 → 聚合 → 诊断 |

### `diagnostics/`

| 文件 | 作用 |
| --- | --- |
| `representation.py` | 流式统计客户端中间表示的均值、协方差、客户端间 L2 / Frobenius 距离 |
| `gradient.py` | 在固定服务器参数下，分别计算各客户端对服务器 LoRA 的梯度、范数、两两余弦相似度 |
| `adaptation.py` | 组合表示与梯度探测；比较两个快照的变化 |

表示诊断使用流式一阶/二阶矩，不保存完整激活值，适合较大规模实验。

### `experiments/`

| 文件 | 作用 |
| --- | --- |
| `core/single_run.py` | 单次实验执行器：建数据、建模型、建优化器、跑多轮、保存产物 |
| `runner.py` | 多轮训练循环与停止阶段控制 |
| `run_heterogeneity.py` | 遍历异构强度 × 随机种子，调用单次执行器 |
| `summarize_heterogeneity.py` | 读取 `study_metadata.json` 与各实验 JSONL，生成跨种子统计 CSV |
| `visualize_heterogeneity.py` | 读取汇总 CSV，生成 PNG/PDF 图表 |
| `run_smoke_test.py` | 独立的端到端冒烟脚本 |
| `analyze_heterogeneity.py` | 旧版单种子分析脚本 |
| `visualize_heterogeneity_pilot.py` | 旧版可视化脚本，依赖 `analyze_heterogeneity.py` 的产物 |

### `utils/`

| 文件 | 作用 |
| --- | --- |
| `config.py` | YAML 加载、字段校验、`ConfigError` |
| `device.py` | `resolve_device()` 与 `autocast_context()` 设备/精度辅助 |
| `experiment_logger.py` | 写 `metrics.csv`、`diagnostics.jsonl`、可选原始 Tensor |
| `checkpoint.py` / `logger.py` / `seed.py` | 预留占位，当前为空 |

### `tests/`

覆盖数据生成、模型切分、LoRA、聚合、SplitFed Round、诊断、配置、异构实验、汇总与绘图等模块。测试是理解模块契约最直接的入口。

---

## 3. 数据流

```text
configs/*.yaml
     │  load_config + validate_config
     ▼
build_federated_datasets(config)
     │  全局类别原型 + 每客户端偏移
     │  每客户端: train_dataset + probe_dataset
     ▼
build_federated_models(config)
     │  client blocks + server blocks
     │  多客户端深拷贝，共享一个 server
     ▼
build_optimizer(config["training"])
     │  客户端 / 服务器优化器
     ▼
for round in 1..num_rounds:
     │
     ├─ capture_round_diagnostics()      # round_start
     │
     ├─ train_federated_round()
     │    ├─ 各客户端前向得到 hidden_states
     │    ├─ 拼接所有客户端激活值
     │    ├─ 服务器一次前向 + 反向
     │    ├─ 梯度按 batch 拆回各客户端
     │    ├─ 各客户端反向 + step
     │    └─ 服务器 step
     │
     ├─ capture_round_diagnostics()      # pre_aggregation
     │
     ├─ aggregate_client_models()        # 样本数加权 FedAvg + 广播
     │
     └─ capture_round_diagnostics()      # post_aggregation
          │
          ├─ compare(round_start, pre_aggregation)      -> local_training_change
          └─ compare(pre_aggregation, post_aggregation) -> aggregation_change
     ▼
ExperimentLogger
     ├─ metrics.csv          # 每轮 × 每客户端一行
     └─ diagnostics.jsonl    # 每轮一行，含三阶段压缩快照
     ▼
run_single_experiment 额外保存
     ├─ config.yaml
     ├─ metadata.json
     ├─ initial_model_state.pt
     ├─ final_checkpoint.pt
     └─ run_summary.json
```

异构实验在单次实验之上再多一层循环：

```text
run_heterogeneity_study
     ├─ 写 study_metadata.json（异构强度、种子、轮数）
     └─ for alpha in levels:
          for seed in seeds:
              run_single_experiment(...) -> alpha_x/seed_y/
```

随后：

```text
summarize_heterogeneity.py
     ├─ 校验 study_metadata.json 与目录完整性
     ├─ per_seed_metrics.csv
     ├─ aggregated_metrics.csv
     ├─ aggregation_effects.csv
     ├─ per_seed_training_metrics.csv
     └─ aggregated_training_metrics.csv

visualize_heterogeneity.py
     └─ plots/*.png, plots/*.pdf
```

---

## 4. 环境安装

要求 Python 3.10+。

```bash
pip install -r requirements.txt
```

依赖：`torch`、`numpy`、`PyYAML`、`pandas`、`matplotlib`、`pytest`。

运行测试：

```bash
python -m pytest -q
```

---

## 5. 如何进行完整训练

### 方式一：冒烟测试（最快）

```bash
python -m experiments.run_smoke_test
```

它会读取 `configs/smoke_test.yaml`，在 `outputs/smoke_test/` 下跑 2 轮小规模训练，用来确认环境、模型、数据、诊断和日志都能跑通。

> 该脚本拒绝覆盖已存在的输出目录，重跑前先删除或重命名 `outputs/smoke_test/`。

### 方式二：单次自定义实验

`run_single_experiment` 没有单独 CLI，可直接在 Python 中调用：

```python
from utils.config import load_config
from experiments.core import run_single_experiment

config = load_config("configs/cpu_train.yaml")

result = run_single_experiment(
    config=config,
    seed=123,
    output_dir="outputs/single_run",
    num_rounds=5,
    train_batch_size=8,
    probe_batch_size=16,
    device="cpu",
    record_diagnostics=True,
    max_batches_per_client=4,
    stop_after_round=5,
    stop_after_stage="post_aggregation",
    max_batches_per_client=1,
)

print(result["summary"])
```

- `client_lr` / `server_lr` 不传时使用配置中的 `training.learning_rate`；
- `device` 显式传入；GPU 实验传 `device="cuda"` 并使用 `configs/gpu_train.yaml`；
- 传 `patience=5, min_delta=1e-4, min_rounds=10` 可启用收敛早停；不传则跑满 `num_rounds`。

### 方式三：完整异构实验（推荐流程）

完整流程分为三步：**训练 → 汇总 → 绘图**。

#### 第 1 步：运行异构训练

通过命令行参数选择配置文件、种子、异构强度和输出目录：

```bash
python -m experiments.run_heterogeneity \
    --config configs/cpu_train.yaml \
    --output outputs/heterogeneity_study
```

种子和异构强度优先读取配置：

- `experiment.seeds`
- `data.heterogeneity_levels`

`configs/cpu_train.yaml` 当前定义为：

```text
seeds  = [42]
alphas = [0.0, 0.5, 1.0]
```

配置中未提供这些字段时，回退到内置的 5 个种子 × 6 档异构强度。

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--config` | 基础 YAML，默认 `configs/cpu_train.yaml` |
| `--output` | 输出根目录，默认 `outputs/heterogeneity_study` |
| `--seeds` | 默认读取 `experiment.seeds`，未配置时为内置 5 个种子 |
| `--alphas` | 默认读取 `data.heterogeneity_levels`，未配置时为内置 6 档 |
| `--rounds` | 训练轮数，默认读取 `training.rounds` |
| `--train-batch-size` | 训练 batch，默认读取 `training.batch_size` |
| `--probe-batch-size` | 诊断 batch，默认读取 `diagnostics.probe_batch_size`（否则 16） |
| `--device` | `cpu` / `cuda` / `auto`，默认读取 `runtime.device` |
| `--client-lr` / `--server-lr` | 覆盖配置中的学习率 |
| `--max-batches-per-client` | 默认读取 `training.max_batches_per_client` |
| `--patience` | 连续多少轮无有效改善后早停；默认关闭 |
| `--min-delta` | 判定为有效改善所需的最小损失下降量 |
| `--min-rounds` | 允许早停前至少完成的轮数 |
| `--overwrite` | 输出目录已存在时先删除再运行 |

例如用 GPU 大配置跑完整矩阵：

```bash
python -m experiments.run_heterogeneity \
    --config configs/gpu_train.yaml \
    --output outputs/heterogeneity_gpu \
    --device cuda
```

脚本会写出 `<output>/study_metadata.json`，供汇总阶段校验实验矩阵。

> 不加 `--overwrite` 时，脚本拒绝写入非空目录。

#### 收敛早停

默认是固定轮数训练。加上 `--patience` 后启用基于训练损失的早停：

```bash
python -m experiments.run_heterogeneity \
    --config configs/cpu_train.yaml \
    --output outputs/heterogeneity_study \
    --rounds 50 \
    --patience 5 \
    --min-delta 1e-4 \
    --min-rounds 10
```

判定规则：

- 当前轮 `mean_loss` 比历史最优至少下降 `min_delta`，视为有效改善，计数器清零；
- 否则“未改善轮数”加一；
- 连续 `patience` 轮未改善，且已完成至少 `min_rounds` 轮，则提前停止；
- 每个实验的 `run_summary.json` 会记录 `converged`、`best_loss` 和 `executed_rounds`。

注意：不同种子/异构度的实验可能停在不同轮次。汇总脚本会允许这种“缺少末尾轮次”的情况（但拒绝中间空洞），跨种子统计按实际存在的轮次计算；图表会使用所有 α 都能到达的最大公共轮次做横向比较。

#### 第 2 步：汇总跨种子统计

```bash
python -m experiments.summarize_heterogeneity --input outputs/heterogeneity_study
```

它会先校验 `study_metadata.json` 中声明的实验矩阵与实际目录是否一致，然后生成：

- `per_seed_metrics.csv`
- `aggregated_metrics.csv`
- `aggregation_effects.csv`
- `per_seed_training_metrics.csv`
- `aggregated_training_metrics.csv`
- `summary_report.json`

> 如果输出目录是旧版本脚本生成的（缺少 `study_metadata.json`），汇总会直接报错，需要重新运行第 1 步。

#### 第 3 步：生成图表

```bash
python -m experiments.visualize_heterogeneity \
    --input outputs/heterogeneity_study \
    --timeseries-alpha 0.6
```

图表输出到 `outputs/heterogeneity_study/plots/`，同时生成 PNG 和 PDF。

### GPU 训练

将 `configs/gpu_train.yaml` 传给 `run_single_experiment`，并显式指定设备：

```python
config = load_config("configs/gpu_train.yaml")

run_single_experiment(
    config=config,
    seed=42,
    output_dir="outputs/gpu_run",
    num_rounds=50,
    train_batch_size=32,
    probe_batch_size=256,
    device="cuda",
)
```

`utils/device.py` 中的 `resolve_device()` / `autocast_context()` 提供了 `auto` 设备回退与 FP16/BF16 上下文的现成实现，可用于自定义入口脚本。

---

## 6. 输出文件说明

### 单次实验目录（`outputs/.../alpha_x/seed_y/`）

| 文件 | 内容 |
| --- | --- |
| `config.yaml` | 本次实验实际使用的完整配置 |
| `metadata.json` | 种子、设备、客户端偏移、实际学习率、batch、轮数等 |
| `initial_model_state.pt` | 训练开始前的模型参数快照 |
| `final_checkpoint.pt` | 最终客户端/服务器参数与优化器状态 |
| `metrics.csv` | 每轮 × 每客户端的训练损失、三阶段均值/方差/梯度范数、聚合前后变化 |
| `diagnostics.jsonl` | 每轮一行，包含三阶段完整诊断摘要与阶段间变化 |
| `run_summary.json` | 执行轮数、最终损失、停止位置、是否收敛、最优损失 |
| `raw/round_xxxx.pt` | 可选：完整原始诊断 Tensor |

### 研究级输出（`outputs/heterogeneity_pilot/`）

| 文件 | 内容 |
| --- | --- |
| `study_metadata.json` | 声明的异构强度、种子、轮数与基础超参数 |
| `pilot_summary.csv` | 每个实验的汇总（损失、完成轮数等） |
| `per_seed_metrics.csv` | 每 seed × 每轮 × 每阶段 × 每指标的明细 |
| `aggregated_metrics.csv` | 跨 seed 的均值/标准差 |
| `aggregation_effects.csv` | 每个 seed × 每轮的 FedAvg 前后变化 |
| `per_seed_training_metrics.csv` | 每 seed × 每轮的训练损失 |
| `aggregated_training_metrics.csv` | 跨 seed 的训练损失均值/标准差 |
| `summary_report.json` | 汇总过程记录 |
| `plots/` | 10 张 PNG/PDF 图表 |

---

## 7. 图表解读

`visualize_heterogeneity.py` 会生成 10 张图。图中误差棒/阴影带表示跨随机种子的标准差；默认 5 个种子时，误差棒/阴影带即跨种子波动。

### 图 1：`01_mean_distance_vs_alpha`

- **X 轴**：异构强度 α。
- **Y 轴**：最终轮 `post_aggregation` 阶段，客户端中间表示均值之间的平均 L2 距离。
- **含义**：客户端特征分布整体差多远。α 越大，客户端偏移越强，该距离通常越大。

### 图 2：`02_covariance_distance_vs_alpha`

- **Y 轴**：最终轮客户端表示协方差矩阵之间的平均 Frobenius 距离。
- **含义**：不仅看均值，还看特征分布的“形状”。即使均值接近，不同客户端的方差/相关性结构也可能不同。α 增大时通常距离上升。

### 图 3：`03_gradient_cosine_vs_alpha`

- **Y 轴**：最终轮各客户端对服务器 LoRA 梯度的两两余弦相似度均值。
- **含义**：客户端梯度方向是否一致。越接近 1 越一致，越低表示梯度冲突越严重。异构性越强，通常该值越低，说明服务器侧 LoRA 面临更大的梯度方向冲突。

### 图 4：`04_gradient_norm_vs_alpha`

- **Y 轴**：最终轮各客户端服务器 LoRA 梯度范数的均值。
- **含义**：梯度幅度。它反映不同异构强度下优化信号强弱；与余弦相似度结合看，可以区分“方向冲突”与“幅度变化”。

### 图 5：`05_gradient_cosine_vs_round`

- **X 轴**：训练轮次。
- **Y 轴**：客户端服务器 LoRA 梯度的两两余弦相似度。
- **三条曲线**：`round_start`（本地训练前）、`pre_aggregation`（本地训练后）、`post_aggregation`（FedAvg 后）。
- **含义**：观察一个 Round 内梯度一致性如何变化。通常本地训练会让客户端梯度方向进一步分化，而 FedAvg 会在 `post_aggregation` 把参数拉回，使余弦相似度回升。

### 图 6：`06_mean_distance_vs_round`

- **Y 轴**：客户端表示均值之间的平均 L2 距离。
- **三条曲线**：同样对应三个诊断阶段。
- **含义**：观察表示差异随训练轮次的演化，以及每轮 FedAvg 是否把客户端表示重新拉近。`pre_aggregation` 与 `post_aggregation` 的间距直观展示了聚合的“收敛”作用。

### 图 7a：`07a_aggregation_mean_distance`

- **Y 轴**：FedAvg 导致的平均表示距离变化（`post - pre`），先在每个 seed 内对轮次取平均，再跨 seed 取平均。
- **含义**：负值表示聚合减小了客户端表示差异；负得越多，说明聚合修复作用越强。通常 α 越大，聚合带来的下降幅度越大。

### 图 7b：`07b_aggregation_covariance_distance`

- **Y 轴**：FedAvg 导致的协方差距离变化。
- **含义**：聚合是否也修正了特征分布的“形状差异”。与图 7a 结合，可以判断聚合主要统一了均值，还是也统一了方差结构。

### 图 7c：`07c_aggregation_gradient_cosine`

- **Y 轴**：FedAvg 导致的梯度余弦相似度变化。
- **含义**：正值表示聚合后客户端梯度方向更一致，即 FedAvg 缓解了梯度冲突；负值则相反。

### 图 8：`08_training_loss_vs_alpha`

- **Y 轴**：最终轮训练损失（跨 seed 均值 ± 标准差）。
- **含义**：异构强度对最终优化效果的影响。通常 α 增大时损失上升，表示更强的特征偏移使训练更难。

### 推荐阅读顺序

1. 图 1–4：异构强度对最终表示与梯度的静态影响；
2. 图 5–6：一轮训练内部三个阶段如何演化；
3. 图 7a–7c：FedAvg 到底修复了什么；
4. 图 8：这些机制变化最终是否反映到损失上。

---

## 8. 配置与当前实现边界

为避免误读实验结果，以下几点需要明确：

- **默认固定轮数，可选收敛早停**：不传 `--patience` 时严格跑满 `--rounds`；传入后按训练损失连续若干轮无改善提前停止。
- **每轮聚合一次**：训练循环每轮结束都会执行 FedAvg；`aggregation.interval` 目前只参与配置校验（以及 `post_aggregation` 停止条件的整除检查），不会跳过聚合轮次。
- **优化器由配置驱动**：`training.optimizer` 支持 `sgd` / `adam` / `adamw`；学习率、权重衰减、betas 从配置读取，函数参数 `client_lr` / `server_lr` 可覆盖。
- **轮数/batch/设备由入口解析**：`run_single_experiment` 本身不会自动读取 `training.rounds`、`training.batch_size`、`runtime.device`；`run_heterogeneity` CLI 会把它们作为默认值解析后传入，也可用 `--rounds`、`--train-batch-size`、`--device` 覆盖。
- **`local_epochs`** 当前仅做校验，未在训练循环中使用。
- **混合精度**：`utils/device.py` 提供 `autocast_context()`，但当前单次执行器未自动启用。
- **占位模块**：`metrics/communication.py`、`metrics/evaluation.py`、`utils/checkpoint.py`、`utils/logger.py`、`utils/seed.py`、`main.py` 目前为空，属于预留扩展点。

---

## 9. 测试

```bash
python -m pytest -q
```

测试覆盖：

- 配置加载与非法配置校验；
- 合成数据的形状、可复现性、异构强度与标签分布；
- 模型切分、LoRA 形状/梯度/合并权重；
- 激活值拼接与梯度缩放；
- FedAvg 加权聚合；
- SplitFed Round 的停止阶段；
- 收敛早停判定、`min_rounds` 保护与汇总对早停实验的兼容；
- 表示/梯度/聚合前后诊断；
- 单次实验、异构实验、汇总与可视化。

---

## 10. 扩展方向

- 在 `metrics/` 中继续实现通信量、收敛速度、最终评估精度（收敛早停已有基础实现）；
- 将 `runtime.device` 与 `autocast_context()` 接入单次执行器，实现自动设备选择与混合精度；
- 支持更多聚合算法（当前仅 FedAvg）；
- 将 `aggregation.interval` 真正接入训练循环；
- 支持真实数据集与更复杂的切分策略。
