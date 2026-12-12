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

以下命令都在项目根目录执行。统一使用 **python -m** 运行，避免包导入问题。

### 第 1 步：训练

```bash
python -m experiments.run_heterogeneity
```

- 默认读取 **configs/cpu_train.yaml**。
- 默认输出目录为 **output.root** 下的 **heterogeneity_study**；默认配置下即 **outputs/heterogeneity_study**。
- 同一目录重跑时加 **--overwrite**，或换一个 **--output**。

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
output/
├── study_metadata.json          # 实验矩阵与超参数
├── pilot_summary.csv            # 每次实验的汇总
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

默认读取 **outputs/heterogeneity_study**。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| **--input PATH** | **outputs/heterogeneity_study** | 实验结果根目录 |
| **-h, --help** | — | 查看帮助 |

汇总产物：

```text
output/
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

默认读取 **outputs/heterogeneity_study**，图表写入输入目录下的 **plots/**，同时生成 PNG 和 PDF。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| **--input PATH** | **outputs/heterogeneity_study** | 汇总结果根目录 |
| **--timeseries-alpha FLOAT** | **0.6** | 图 5、图 6 使用的异构强度 |
| **-h, --help** | — | 查看帮助 |

---

## 3. 产出图解释

图中误差棒和阴影带表示跨随机种子的标准差。图 1–4、图 8 使用所有 α 都能到达的最大公共轮次；图 5–6 使用 **--timeseries-alpha** 指定的 α。

### 图 1：**01_mean_distance_vs_alpha**

- X 轴：异构强度 α。
- Y 轴：最终公共轮 **post_aggregation** 阶段，客户端中间表示均值之间的平均 L2 距离。
- 含义：客户端表示整体差多远。α 越大，客户端偏移越强，距离通常越大。

### 图 2：**02_covariance_distance_vs_alpha**

- X 轴：异构强度 α。
- Y 轴：客户端表示协方差矩阵之间的平均 Frobenius 距离。
- 含义：衡量特征分布“形状”的差异。即使均值接近，不同客户端的方差/相关性结构也可能不同。

### 图 3：**03_gradient_cosine_vs_alpha**

- X 轴：异构强度 α。
- Y 轴：客户端对服务器 LoRA 梯度的两两余弦相似度均值。
- 含义：客户端梯度方向是否一致。值越接近 1 越一致，越低说明梯度冲突越严重。

### 图 4：**04_gradient_norm_vs_alpha**

- X 轴：异构强度 α。
- Y 轴：客户端服务器 LoRA 梯度范数的均值。
- 含义：梯度幅度。与图 3 结合，可区分“方向冲突”和“幅度变化”。

### 图 5：**05_gradient_cosine_vs_round**

- X 轴：训练轮次。
- Y 轴：客户端服务器 LoRA 梯度的两两余弦相似度。
- 三条曲线：**round_start**（本地训练前）、**pre_aggregation**（本地训练后）、**post_aggregation**（FedAvg 后）。
- 含义：观察一轮内梯度一致性如何变化。通常本地训练会加剧分化，FedAvg 后回升。

### 图 6：**06_mean_distance_vs_round**

- X 轴：训练轮次。
- Y 轴：客户端表示均值之间的平均 L2 距离。
- 三条曲线：对应三个诊断阶段。
- 含义：观察表示差异随训练轮次的演化，以及每轮 FedAvg 是否把客户端表示重新拉近。**pre_aggregation** 与 **post_aggregation** 的间距直接体现聚合的收敛作用。

### 图 7a：**07a_aggregation_mean_distance**

- X 轴：异构强度 α。
- Y 轴：FedAvg 导致的平均表示距离变化（**post - pre**），先在每个 seed 内对轮次取平均，再跨 seed 取平均。
- 含义：负值表示聚合减小了客户端表示差异；负得越多，聚合修复作用越强。

### 图 7b：**07b_aggregation_covariance_distance**

- X 轴：异构强度 α。
- Y 轴：FedAvg 导致的协方差距离变化。
- 含义：聚合是否也修正了特征分布形状的差异。与图 7a 对比，可判断聚合主要统一了均值还是也统一了方差结构。

### 图 7c：**07c_aggregation_gradient_cosine**

- X 轴：异构强度 α。
- Y 轴：FedAvg 导致的梯度余弦相似度变化（**post - pre**）。
- 含义：正值表示聚合后客户端梯度方向更一致，即 FedAvg 缓解了梯度冲突；负值则相反。

### 图 8：**08_training_loss_vs_alpha**

- X 轴：异构强度 α。
- Y 轴：最终公共轮的训练损失（跨 seed 均值 ± 标准差）。
- 含义：异构强度对最终优化效果的影响。通常 α 增大时损失上升。

### 推荐阅读顺序

1. 图 1–4：异构强度对表示与梯度的静态影响；
2. 图 5–6：一轮训练内部三个阶段的演化；
3. 图 7a–7c：FedAvg 修复了什么；
4. 图 8：这些机制变化最终是否反映到损失上。
