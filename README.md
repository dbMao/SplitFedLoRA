# SplitFedLoRA 使用说明

## 1. 配置文件字段说明

配置文件位于 **configs/**：

- **configs/cpu_train.yaml**：CPU 参考实验；
- **configs/gpu_train.yaml**：GPU 大模型实验。

表中默认值以 **cpu_train.yaml** 为准。“生效”表示该字段当前会被训练流程读取；标记为“仅校验”的字段暂时不改变训练行为。

### experiment

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **name** | str | **splitfedlora_cpu_train** | 实验名 | 仅校验 |
| **seed** | int | **42** | 单次实验的随机种子 | 是 |
| **seeds** | list[int] | **[42]** | 异构实验遍历的种子列表 | 是 |

### runtime

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **device** | str | **cpu** | **cpu** / **cuda** / **auto** | 是 |
| **threads** | int | **4** | CPU 线程数，调用 **torch.set_num_threads** | 是 |
| **allow_fallback** | bool | **false** | CUDA 不可用时是否回退 CPU | 是 |
| **mixed_precision** | bool | **false** | 是否启用混合精度 | 否 |
| **precision** | str | **fp16** | **fp16** / **bf16** | 否 |
| **stop.after_round** | int/null | **5** | 单次实验提前停止轮次 | 仅校验 |
| **stop.after_phase** | str/null | **post_aggregation** | **round_start** / **pre_aggregation** / **post_aggregation** | 仅校验 |

### data

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **num_clients** | int | **3** | 客户端数量 | 是 |
| **train_samples_per_client** | int | **64** | 每客户端训练样本数 | 是 |
| **probe_samples_per_client** | int | **32** | 每客户端固定诊断样本数 | 是 |
| **input_dim** | int | **16** | 输入特征维度 | 是 |
| **sequence_length** | int | **64** | 序列长度 | 是 |
| **num_classes** | int | **3** | 分类类别数 | 是 |
| **heterogeneity** | float | **0.5** | 单次实验的异构强度，范围 **[0,1]** | 是 |
| **heterogeneity_levels** | list[float] | **[0.0, 0.5, 1.0]** | 异构实验遍历的强度列表 | 是 |
| **noise_std** | float | **0.15** | 数据生成噪声标准差 | 是 |
| **shift_scale** | float | **1.0** | 客户端特征偏移尺度 | 是 |

### model

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **hidden_dim** | int | **128** | Transformer 隐藏维度 | 是 |
| **num_heads** | int | **4** | 注意力头数，需整除 **hidden_dim** | 是 |
| **num_layers** | int | **4** | Transformer Block 总层数 | 是 |
| **ffn_hidden_dim** | int | **512** | FFN 中间维度，缺省为 **hidden_dim * 4** | 是 |
| **split_layer** | int | **2** | 客户端持有的层数，需满足 **1 <= split_layer < num_layers** | 是 |
| **dropout** | float | **0.0** | Transformer dropout | 是 |

### lora

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **rank** | int | **4** | LoRA 秩，不得超过 **hidden_dim** | 是 |
| **alpha** | float | **8** | LoRA 缩放系数 | 是 |
| **dropout** | float | **0.0** | LoRA 分支 dropout | 是 |

### training

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **rounds** | int | **5** | 通信/训练轮数 | 是 |
| **local_epochs** | int | **1** | 本地 epoch 数 | 仅校验 |
| **batch_size** | int | **8** | 客户端训练 batch 大小 | 是 |
| **max_batches_per_client** | int | **4** | 每客户端每轮最多训练 batch 数；缺省不限制 | 是 |
| **optimizer** | str | **sgd** | **sgd** / **adam** / **adamw** | 是 |
| **learning_rate** | float | **0.01** | 客户端与服务器学习率 | 是 |
| **weight_decay** | float | **0.01** | 权重衰减 | 是 |
| **betas** | list[float] | **[0.9, 0.999]** | Adam/AdamW 的 betas；SGD 不使用 | 是 |
| **gradient_clip_norm** | float | **1.0** | 梯度裁剪阈值 | 否 |
| **patience** | int/null | **null** | 连续多少轮无改善后早停；**null** 关闭 | 是 |
| **min_delta** | float | **0.0** | 判定有效改善所需的最小损失下降量 | 是 |
| **min_rounds** | int | **1** | 允许早停前至少完成的轮数 | 是 |

### aggregation

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **method** | str | **fedavg** | 聚合方法，目前仅支持 **fedavg** | 是 |
| **interval** | int | **1** | 聚合间隔 | 仅校验 |

> 当前训练循环每轮都会执行一次 FedAvg，**interval** 不控制跳轮。

### diagnostics

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **enabled** | bool | **true** | 是否记录诊断；对应 **record_diagnostics** | 是 |
| **representation** | bool | **true** | 表示诊断开关 | 否 |
| **gradient** | bool | **true** | 梯度诊断开关 | 否 |
| **optimizer_state** | bool | **true** | 优化器状态诊断开关 | 否 |
| **adaptation** | bool | **true** | 聚合前后变化诊断开关 | 否 |
| **every_n_rounds** | int | **1** | 每多少轮记录一次诊断 | 仅校验 |
| **probe_batch_size** | int | **16** | 诊断 Probe DataLoader 的 batch 大小 | 是 |
| **max_probe_samples_per_client** | int | **32** | Probe 最大采样数 | 仅校验 |
| **save_raw** | bool | **false** | 是否保存每轮原始诊断 Tensor | 是 |

### output

| 字段 | 类型 | 默认值 | 说明 | 生效 |
| --- | --- | --- | --- | --- |
| **root** | str | **outputs** | 输出根目录；默认实验目录为 **output.root** 下的 **heterogeneity_study** | 是 |
| **save_checkpoints** | bool | **true** | 是否保存 checkpoint | 否 |
| **checkpoint_every_rounds** | int | **1** | checkpoint 保存间隔 | 否 |

### GPU 配置差异

**gpu_train.yaml** 主要差异：**device: cuda**、**num_clients: 10**、**train_samples_per_client: 1000**、**hidden_dim: 256**、**num_layers: 8**、**split_layer: 4**、**rounds: 50**、**batch_size: 32**。它没有配置 **seeds** 和 **heterogeneity_levels**，因此异构实验会回退到内置的 5 个种子 × 6 档异构强度。

---

## 2. 完整实验流程与命令行参数

训练、汇总、绘图命令都在项目根目录执行，统一使用 **python -m** 运行，避免包导入问题。环境准备阶段则先在外层目录创建虚拟环境。

### 运行前准备

需要 Python 3.10 及以上。首次使用先安装依赖：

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

- 默认读取 **configs/cpu_train.yaml**。
- 默认创建 **output/heterogeneity_study** 存放结果
- 重跑时加 **--overwrite** 覆盖上一次结果

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| **--config PATH** | **configs/cpu_train.yaml** | 基础配置文件 |
| **--output PATH** | **output.root/heterogeneity_study** | 覆盖输出目录 |
| **--seeds INT...** | **experiment.seeds**，否则内置 5 个种子 | 随机种子列表 |
| **--alphas FLOAT...** | **data.heterogeneity_levels**，否则内置 6 档 | 异构强度列表 |
| **--rounds INT** | **training.rounds** | 训练轮数 |
| **--train-batch-size INT** | **training.batch_size** | 训练 batch 大小 |
| **--probe-batch-size INT** | **diagnostics.probe_batch_size**，否则 16 | 诊断 batch 大小 |
| **--device {cpu,cuda,auto}** | **runtime.device** | 运行设备 |
| **--client-lr FLOAT** | **training.learning_rate** | 客户端学习率 |
| **--server-lr FLOAT** | **training.learning_rate** | 服务器学习率 |
| **--max-batches-per-client INT** | **training.max_batches_per_client**，否则不限制 | 每客户端每轮最多 batch 数 |
| **--patience INT** | **training.patience**，否则关闭 | 连续多少轮无改善后早停 |
| **--min-delta FLOAT** | **training.min_delta**，否则 **0.0** | 有效改善的最小损失下降量 |
| **--min-rounds INT** | **training.min_rounds**，否则 **1** | 早停前至少完成的轮数 |
| **--save-raw-diagnostics** | **diagnostics.save_raw** | 强制保存原始诊断 Tensor |
| **--no-save-raw-diagnostics** | **diagnostics.save_raw** | 强制不保存原始诊断 Tensor |
| **--overwrite** | 关闭 | 输出目录非空时先删除 |
| **-h, --help** | — | 查看帮助 |

训练产物：

```text
output/heterogeneity_study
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

默认读取 **outputs/heterogeneity_study**，汇总 CSV 写入该目录下的 **summary/**。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| **--input PATH** | **outputs/heterogeneity_study** | 实验结果根目录 |
| **-h, --help** | — | 查看帮助 |

汇总产物：

```text
output/summary/
├── per_seed_metrics.csv
├── aggregated_metrics.csv
├── aggregation_effects.csv
├── per_seed_training_metrics.csv
├── aggregated_training_metrics.csv
└── summary_report.json
```

### 第 3 步：绘图

```bash
python -m experiments.visualize_heterogeneity
```

默认读取 **outputs/heterogeneity_study/summary** 下的汇总 CSV，图表写入输入目录下的 **plots/**，同时生成 PNG 和 PDF。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| **--input PATH** | **outputs/heterogeneity_study** | 实验结果根目录（程序读取其中的 summary/） |

---

## 3. 产出图解释

只生成 4 张验证该假设所需的图。图中误差棒/阴影带为跨 seed 标准差，每个 α 一条线，X 轴均为训练轮次。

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

### 如何用这 4 张图验证假设

1. 图 1：聚合确实改变了激活分布，且 α 越大越明显；
2. 图 2：这种改变是否传导为服务器梯度变化；
3. 图 3：聚合是否打断了跨轮服务器更新轨迹；
4. 图 4：上述机制是否对应更慢的收敛。
