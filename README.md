# SplitFedLoRA 使用说明

## 1. 完整实验流程

### 运行前准备

需要 Python 3.10 及以上。首次使用先安装依赖：

> 正式训练使用 CIFAR-10 / CIFAR-100。首次运行会自动下载并解压到 **data/cifar/**（约 170MB）；如果网络不可用，可手动把解压后的 **cifar-10-batches-py** / **cifar-100-python** 放到该目录。

```bash
# 在包含 SplitFedLoRA 的最外层目录执行：

# Windows (Git Bash)
python -m venv .venv
source .venv/Scripts/activate
cd SplitFedLoRA
pip install -r requirements.txt

# Windows (PowerShell)
# python -m venv .venv
# .venv\Scripts\Activate.ps1
# cd SplitFedLoRA
# pip install -r requirements.txt

# macOS / Linux
# python3 -m venv .venv
# source .venv/bin/activate
# cd SplitFedLoRA
# pip install -r requirements.txt
```

### 第 1 步：训练

```bash
python -m experiments.run_heterogeneity
```

> 目标目录已存在且非空时加 **--overwrite**，脚本会先删除该目录再运行；不想覆盖时改用 **--output** 指向新目录。

| 参数 | 说明 |
| --- | --- |
| **--config PATH** | 使用其他配置文件，默认 **configs/cpu_train.yaml** |
| **--output PATH** | 使用其他输出目录，默认 **output.root/I={interval}** |
| **--interval INT** | 覆盖配置文件中的 **aggregation.interval** |
| **--rounds INT** | 覆盖 **training.rounds**（安全上限，不是目标轮数） |
| **--overwrite** | 上述输出目录非空时加该参数，覆盖原结果 |

> 训练默认启用基于训练损失的早停：连续 **training.patience** 轮没有至少 **training.min_delta** 的改善就停止，且至少跑 **training.min_rounds** 轮。**training.rounds** 只是安全上限。CPU 默认最多 100 轮（patience=15 / min_delta=0.001 / min_rounds=30）。
>
> **run_summary.json** 和 **study_summary.csv** 中的 **converged** 表示是否触发早停；**hit_max_rounds=true** 表示跑到上限仍未收敛，此时应增大 **training.rounds** 或调整 **patience/min_delta**。

训练默认输出 **outputs/I={interval}**；汇总和绘图默认读取 **outputs/I=1**。如果训练用了其他 I 或 **--output**，需要给后两步加 **--input** 指向对应目录。

GPU 配置示例：

```bash
python -m experiments.run_heterogeneity \
    --config configs/gpu_train.yaml \
    --output outputs/heterogeneity_gpu \
    --overwrite
```

训练产物(整个outputs都会自动创建,给汇总脚本用的)：

```text
outputs/I={interval}
├── study_metadata.json          # 实验矩阵与超参数
├── study_summary.csv            # 每次实验的汇总
└── alpha_x/seed_y/               
    ├── config.yaml              
    ├── metadata.json            
    ├── initial_model_state.pt
    ├── final_checkpoint.pt
    ├── metrics.csv
    ├── diagnostics.jsonl
    ├── run_summary.json
    └── raw/                     # save_raw=true 时存在
```

### 第 2 步：汇总

```bash
python -m experiments.summarize_heterogeneity
```

默认读取 **outputs/I=1**，输出到该目录下的 **summary/**。如果训练时用了其他 I 或 **--output**，加 **--input** 指向该目录即可，例如训练时输出到了outputs/test：

```bash
python -m experiments.summarize_heterogeneity --input outputs/test
```

汇总产物(给绘图脚本用的)：

```text
outputs/I={interval}/summary/
├── per_seed_metrics.csv
├── aggregated_metrics.csv
├── aggregation_effects.csv
├── round_change_comparison.csv
├── aggregated_change_comparison.csv
├── per_seed_training_metrics.csv
├── aggregated_training_metrics.csv
└── summary_report.json
```

其中 **per_seed_training_metrics.csv** 和 **aggregated_training_metrics.csv** 还包含 **test_loss**、**test_accuracy**（全局 CIFAR 测试集）。

**round_change_comparison.csv** 逐轮对比“本地训练变化”和“聚合边界变化”；**aggregated_change_comparison.csv** 按 `aggregated` 分组给出跨 seed 均值/标准差。非聚合轮的 `aggregation_*` 字段留空，避免把“没有聚合”误当成“聚合漂移为 0”。

### 第 3 步：绘图

```bash
python -m experiments.visualize_heterogeneity
```

默认读取 **outputs/I=1/summary**，图表输出到**outputs/I=1/plots/**，同时生成 PNG 和 PDF。
若汇总输出目录被修改了，同样用 **--input** 指向 该目录：

```bash
python -m experiments.visualize_heterogeneity --input outputs/xxx
```

---

## 2. 产出图解释

图中误差棒/阴影带为跨 seed 标准差，每个 α 一条线，X 轴均为训练轮次。

### 图 1：01_activation_shift_vs_round

- 左子图：mean_shift，聚合前后客户端表示均值的 L2 变化。
- 右子图：covariance_shift，聚合前后协方差矩阵的 Frobenius 变化。
- 含义：聚合改变激活分布的程度，是服务器与客户端失配的直接来源。α 越大，偏移通常越大。

### 图 2：02_server_gradient_change_vs_round

- 左子图：gradient_direction_similarity，聚合前后服务器 LoRA 梯度的余弦相似度。
- 右子图：gradient_shift，聚合前后梯度的 L2 变化。
- 含义：聚合边界上服务器梯度被改变多少。方向相似度越接近 1、shift 越小，说明聚合对服务器梯度的扰动越弱。

### 图 3：03_trajectory_stability_vs_round

- 左子图：post_to_next_pre_similarity，上一轮聚合后梯度与下一轮训练后梯度的余弦相似度。
- 右子图：server_update_similarity，相邻两轮服务器参数更新方向的余弦相似度。
- 含义：跨轮服务器轨迹是否稳定。值越低，说明聚合后服务器更新轨迹被改变得越明显。
- 旧实验输出没有轨迹字段时，这张图会自动跳过。

### 图 4：04_training_loss_vs_round

- Y 轴：训练损失（跨 seed 均值 ± 标准差）。
- 含义：比较不同 α 的收敛速度。α 越大，曲线通常下降越慢、尾部越高。

### 图 5：05_local_vs_aggregation_shift_vs_round

- 左子图：混合分布均值漂移；右子图：混合分布协方差漂移。
- 实线：普通本地训练变化（非聚合轮）；虚线：聚合边界变化（聚合轮）。
- 优先使用服务器实际看到的拼接混合分布指标；旧实验没有时退回逐客户端平均指标。
- 含义：直接比较“聚合边界跳变”和“普通一轮本地训练漂移”谁更大。

### 图 6：06_change_ratio_vs_round

- 左/右子图：聚合漂移 / 本地训练漂移（均值、协方差）。
- 水平虚线为 1.0；高于 1 表示聚合边界漂移超过普通本地训练漂移。
- 只在聚合轮有点。

### 图 7/8：07/08_local_shift_by_round_type

- 图 7：均值漂移；图 8：协方差漂移。
- 柱状图对比“聚合轮上的本地训练变化”和“非聚合轮上的本地训练变化”。
- 含义：检查聚合后客户端被同质化，是否让下一轮本地训练漂移变大/变小。

> 旧实验没有 `round_change_comparison.csv` 时，图 5-8 会自动跳过。

### 跨 I 对比图：interval_comparison

由 **experiments.compare_intervals** 生成，读取多个 `outputs/I=*/summary/round_change_comparison.csv`：

- 左上：本地训练漂移 vs 聚合边界漂移（均值），横轴 I。
- 右上：本地训练漂移 vs 聚合边界漂移（协方差），横轴 I。
- 左下：聚合 / 本地漂移比值，水平线 1.0。
- 右下：聚合轮 vs 非聚合轮上的本地训练漂移。

## 3. 配置文件字段说明

配置文件位于 **configs/**：

- **configs/cpu_train.yaml**：CIFAR CPU 正式验证实验；
- **configs/gpu_train.yaml**：GPU 大规模实验。

通过 **data.dataset** 在 **cifar10** / **cifar100** 之间切换；没有单独的 CIFAR-100 配置文件。

表中默认值以 **cpu_train.yaml** 为准。“生效”表示该字段当前会被训练流程读取；标记为“仅校验”的字段暂时不改变训练行为。

### experiment

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **name** | str | **splitfedlora_cpu_validation** | 实验名 | 仅校验 |
| **seed** | int | **42** | 单次实验的随机种子 | 是 |
| **seeds** | list[int] | **[42, 666, 789]** | 异构实验遍历的种子列表 | 是 |

### runtime

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **device** | str | **cpu** | **cpu** / **cuda** / **auto** | 是 |
| **threads** | int | **4** | CPU 线程数，调用 **torch.set_num_threads** | 是 |
| **allow_fallback** | bool | **false** | CUDA 不可用时是否回退 CPU | 是 |
| **mixed_precision** | bool | **false** | 是否启用混合精度 | 否 |
| **precision** | str | **fp16** | **fp16** / **bf16** | 否 |
| **stop.after_round** | int/null | **100** | 单次实验的轮次安全上限；实际通常由训练损失早停先结束 | 仅校验 |
| **stop.after_phase** | str/null | **post_aggregation** | **round_start** / **pre_aggregation** / **post_aggregation** | 仅校验 |

### data

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **dataset** | str | **cifar10** | **cifar10** / **cifar100** | 是 |
| **root** | str | **data/cifar** | 下载/解压目录，相对路径按项目根目录解析 | 是 |
| **num_clients** | int | **3** | 客户端数量 | 是 |
| **num_classes** | int | **10** | 类别数，CIFAR-10 为 10，CIFAR-100 为 100 | 是 |
| **patch_size** | int | **8** | 图像 patch 边长，必须整除 32 | 是 |
| **input_dim** | int | **192** | patch 展平维度，必须等于 **3 * patch_size^2** | 是 |
| **sequence_length** | int | **16** | patch 数量，必须等于 **(32 / patch_size)^2** | 是 |
| **train_samples_per_client** | int | **1000** | 每客户端最多使用的训练样本数 | 是 |
| **probe_samples_per_client** | int | **200** | 每客户端预留的固定诊断样本数 | 是 |
| **test_samples** | int/null | **2000** | 全局测试集最多使用多少张；null 表示使用完整测试集 | 是 |
| **heterogeneity** | float | **0.5** | 单次实验的异构等级，范围 **[0,1]** | 是 |
| **heterogeneity_levels** | list[float] | **[0.0, 0.5, 1.0]** | 异构实验遍历的等级列表 | 是 |
| **dirichlet_alpha_min** | float | **0.1** | 异构等级 1 对应的 Dirichlet 浓度（强标签倾斜） | 是 |
| **dirichlet_alpha_max** | float | **100.0** | 异构等级 0 对应的 Dirichlet 浓度（接近 IID） | 是 |
| **augment** | bool | **true** | 训练集是否启用随机裁剪 + 水平翻转 | 是 |

### model

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **hidden_dim** | int | **256** | Transformer 隐藏维度 | 是 |
| **num_heads** | int | **4** | 注意力头数，需整除 **hidden_dim** | 是 |
| **num_layers** | int | **6** | Transformer Block 总层数 | 是 |
| **ffn_hidden_dim** | int | **1024** | FFN 中间维度，缺省为 **hidden_dim * 4** | 是 |
| **split_layer** | int | **3** | 客户端持有的层数，需满足 **1 <= split_layer < num_layers** | 是 |
| **dropout** | float | **0.0** | Transformer dropout | 是 |
| **use_positional_embedding** | bool | **true** | 是否为 patch 序列启用可学习位置编码 | 是 |

### lora

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **rank** | int | **8** | LoRA 秩，不得超过 **hidden_dim** | 是 |
| **alpha** | float | **8** | LoRA 缩放系数 | 是 |
| **dropout** | float | **0.0** | LoRA 分支 dropout | 是 |

### training

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **rounds** | int | **100** | 通信/训练轮数的安全上限；不是目标轮数 | 是 |
| **local_epochs** | int | **1** | 本地 epoch 数 | 仅校验 |
| **batch_size** | int | **32** | 客户端训练 batch 大小 | 是 |
| **max_batches_per_client** | int | **4** | 每客户端每轮最多训练 batch 数；缺省不限制 | 是 |
| **optimizer** | str | **sgd** | **sgd** / **adam** / **adamw** | 是 |
| **learning_rate** | float | **0.01** | 客户端与服务器学习率 | 是 |
| **weight_decay** | float | **0.01** | 权重衰减 | 是 |
| **betas** | list[float] | **[0.9, 0.999]** | Adam/AdamW 的 betas；SGD 不使用 | 是 |
| **gradient_clip_norm** | float | **1.0** | 梯度裁剪阈值 | 否 |
| **patience** | int/null | **15** | 连续多少轮训练损失没有有效改善后早停；**null** 关闭早停 | 是 |
| **min_delta** | float | **0.001** | 判定有效改善所需的最小训练损失下降量（绝对阈值） | 是 |
| **min_rounds** | int | **30** | 允许早停前至少完成的轮数 | 是 |

### aggregation

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **method** | str | **fedavg** | 聚合方法，目前仅支持 **fedavg** | 是 |
| **interval** | int | **1** | 客户端聚合间隔：每 **interval** 轮执行一次 FedAvg；非聚合轮只做本地训练，服务器仍每轮更新 | 是 |

> **interval=1** 与旧行为完全一致。**interval>1** 时，非聚合轮的 `post_aggregation` 快照等于 `pre_aggregation`，`aggregation_change` 全为 0，并标记 `aggregated=false`；分析聚合边界时应按 `aggregated=true` 过滤。

#### 延迟聚合实验

把 `aggregation.interval` 改成大于 1 的整数，即可让客户端每 I 轮聚合一次：

```yaml
aggregation:
  method: fedavg
  interval: 5
```

- 直接用 **configs/cpu_train.yaml**（或 **configs/gpu_train.yaml**）：把 `aggregation.interval` 改成 1 / 5 / 10。**interval=1 就是原来的每轮聚合**，不改就是原行为。
- 输出目录自动为 `outputs/I={interval}`：I=1 → `outputs/I=1`，I=5 → `outputs/I=5`，I=10 → `outputs/I=10`。
- 也可以用命令行 `--interval` 覆盖配置文件，避免反复编辑：

```bash
# 计划中的三组 I；目标目录已存在时按提示加 --overwrite
python -m experiments.run_heterogeneity --interval 1
python -m experiments.run_heterogeneity --interval 5
python -m experiments.run_heterogeneity --interval 10

# 每个 I 先汇总，再跨 I 对比
python -m experiments.summarize_heterogeneity --input outputs/I=5
python -m experiments.compare_intervals \
    --root outputs \
    --output outputs/interval_comparison
```

- 如果直接编辑配置文件，把 `interval` 改成 5 后运行 `python -m experiments.run_heterogeneity`，输出同样是 `outputs/I=5`。
- `experiments.compare_intervals` 会读取 `--root` 下所有 `I=*/summary/round_change_comparison.csv`，输出 `interval_comparison.csv` 和 `interval_comparison.png/pdf`：横轴为 I，对比本地训练漂移、聚合边界漂移、聚合/本地比值。
- 如果还保留旧的 `outputs/I=1` 结果：它不含新的混合分布指标，若要参与跨 I 对比，建议先备份，再用新代码重跑 I=1（或接受脚本自动退回逐客户端指标）。
- `aggregation_effects.csv` 新增 `aggregated` 列；做边界分析时先过滤 `aggregated=true`。
- 非聚合轮仍然每轮更新服务器，只跳过客户端 FedAvg；`completed_rounds` 仍包含这些轮。
- `diagnostics.jsonl` 的 `local_training_change` / `aggregation_change` 新增 `mixture_mean_shift`、`mixture_variance_shift`、`mixture_covariance_shift` 及其相对值；这些是服务器实际收到的“多客户端拼接激活”混合分布漂移，`metrics.csv` 和汇总 CSV 也会带出。
- 当前配置使用 SGD，聚合后客户端 optimizer state 不会造成额外影响；若改用 Adam/AdamW，聚合只平均模型参数、不平均 optimizer state，建议保持 SGD 或在聚合时重置/聚合优化器状态，避免第二个混淆。
- 目前全局测试评估使用 `clients[0]`。I>1 的非聚合轮各客户端参数不同，因此 `test_accuracy` 是单个客户端视角，不是所有客户端平均。

### diagnostics

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **enabled** | bool | **true** | 是否记录诊断；对应 **record_diagnostics** | 是 |
| **representation** | bool | **true** | 表示诊断开关 | 否 |
| **gradient** | bool | **true** | 梯度诊断开关 | 否 |
| **optimizer_state** | bool | **true** | 优化器状态诊断开关 | 否 |
| **adaptation** | bool | **true** | 聚合前后变化诊断开关 | 否 |
| **every_n_rounds** | int | **1** | 每多少轮记录一次诊断 | 仅校验 |
| **probe_batch_size** | int | **32** | 诊断 Probe DataLoader 的 batch 大小 | 是 |
| **max_probe_samples_per_client** | int | **200** | Probe 最大采样数 | 仅校验 |
| **save_raw** | bool | **false** | 是否保存每轮原始诊断 Tensor | 是 |

### output

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **root** | str | **outputs** | 输出根目录；默认实验目录为 **output.root** 下的 **I={interval}** | 是 |
| **save_checkpoints** | bool | **true** | 是否保存 checkpoint | 否 |
| **checkpoint_every_rounds** | int | **1** | checkpoint 保存间隔 | 否 |

### GPU 配置差异

- **gpu_train.yaml**：**device: cuda**、**patch_size: 4**（**input_dim: 48**、**sequence_length: 64**）、10 客户端、每客户端 5000 训练样本、完整 1 万测试集、hidden 384 / 8 层、最多 300 轮（patience 20 / min_delta 0.0005 / min_rounds 50）、batch 64。
- CPU 验证配置使用 patch 8、3 客户端、每客户端 1000 样本、2000 测试样本、最多 100 轮（patience 15 / min_delta 0.001 / min_rounds 30），适合在 CPU 上看趋势。
- **rounds 只是安全上限**。每个 run 会在训练损失连续 `patience` 轮没有至少 `min_delta` 的改善时提前停止；不同 I / seed 的 `completed_rounds` 可以不同，汇总和绘图按实际轮次处理。
- 切换数据集只需改 **data.dataset** 和 **data.num_classes**；**patch_size** 改变时，**input_dim** 与 **sequence_length** 必须同步修改。

---
