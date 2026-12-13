import json
import random
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from torch.utils.data import DataLoader

from data.partition import build_federated_datasets
from models.factory import build_federated_models

from experiments.runner import run_splitfed_experiment


# =========================================
# 1. 随机种子管理
# =========================================

def set_random_seed(seed: int):
    """
    设置 Python、NumPy 和 PyTorch 随机种子。
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )


# =========================================
# 2. 数据类型转换
# =========================================

def to_serializable(value):
    """
    将 Tensor、NumPy 类型转换为可 JSON 序列化的数据。
    """

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(k): to_serializable(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            to_serializable(v)
            for v in value
        ]

    if isinstance(value, Path):
        return str(value)

    return value


# =========================================
# 3. 模型状态保存
# =========================================

def get_model_states(clients, server):
    """
    获取客户端和服务器的模型状态快照。
    """

    return {
        "clients": [
            {
                key: value.detach().cpu().clone()
                for key, value in client.state_dict().items()
            }
            for client in clients
        ],

        "server": {
            key: value.detach().cpu().clone()
            for key, value in server.state_dict().items()
        },
    }


# =========================================
# 4. 保存 JSON 文件
# =========================================

def save_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            to_serializable(data),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


# =========================================
# 5. 优化器构建
# =========================================

def build_optimizer(
    parameters,
    optimizer_name,
    learning_rate,
    weight_decay,
    betas=None,
):
    """
    根据配置构建优化器。

    optimizer_name 的合法性由 utils.config 负责校验。
    """

    if optimizer_name == "sgd":

        return torch.optim.SGD(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    if optimizer_name == "adam":

        return torch.optim.Adam(
            parameters,
            lr=learning_rate,
            betas=tuple(betas),
            weight_decay=weight_decay,
        )

    if optimizer_name == "adamw":

        return torch.optim.AdamW(
            parameters,
            lr=learning_rate,
            betas=tuple(betas),
            weight_decay=weight_decay,
        )

    raise ValueError(
        f"Unsupported optimizer: {optimizer_name}"
    )


# =========================================
# 6. 通用单次实验执行器
# =========================================

def run_single_experiment(
    config,
    seed,
    output_dir,
    num_rounds,

    train_batch_size=16,
    probe_batch_size=16,

    client_lr=None,
    server_lr=None,

    device="cpu",

    record_diagnostics=True,

    stop_after_round=None,
    stop_after_stage="post_aggregation",

    max_batches_per_client=None,

    save_raw_diagnostics=False,

    patience=None,
    min_delta=0.0,
    min_rounds=1,
):
    """
    执行一次完整的 SplitFedLoRA 实验。

    本函数不负责决定实验变量。
    调用者通过 config 和其他参数控制实验。

    Args:
        config:
            完整实验配置。

        seed:
            随机种子。

        output_dir:
            当前实验的独立输出目录。

        num_rounds:
            最大训练轮数。

        train_batch_size:
            客户端训练 Batch Size。

        probe_batch_size:
            机制诊断 Probe Batch Size。

        client_lr:
            客户端学习率。None 表示使用 training.learning_rate。

        server_lr:
            服务器学习率。None 表示使用 training.learning_rate。

        device:
            CPU 或 CUDA 设备。

        record_diagnostics:
            是否记录三阶段机制诊断。

        stop_after_round:
            指定在哪一轮停止。

        stop_after_stage:
            指定 Round 内停止阶段。

        max_batches_per_client:
            每个客户端每轮最多训练多少个 Batch。

        save_raw_diagnostics:
            是否保存原始诊断 Tensor。

        patience:
            连续多少轮没有有效改善后提前停止。
            None 表示不启用收敛早停。

        min_delta:
            判定为有效改善所需的最小损失下降量。

        min_rounds:
            允许早停前至少完成的轮数。

    Returns:
        本次实验的汇总信息和逐轮训练记录。
    """

    # =====================================
    # 5.1 参数检查
    # =====================================

    if num_rounds < 1:
        raise ValueError(
            "num_rounds must be >= 1."
        )

    if train_batch_size < 1:
        raise ValueError(
            "train_batch_size must be >= 1."
        )

    if probe_batch_size < 1:
        raise ValueError(
            "probe_batch_size must be >= 1."
        )

    if not isinstance(seed, int):
        raise TypeError(
            "seed must be an integer."
        )

    device = torch.device(device)

    # 创建独立配置，避免修改调用者传入的原始配置
    config = copy.deepcopy(config)

    # 确保数据生成使用当前实验指定的随机种子
    config["experiment"]["seed"] = seed

    # =====================================
    # 5.1.1 CPU 线程数
    # =====================================

    threads = config.get("runtime", {}).get("threads")

    if threads is not None:
        torch.set_num_threads(int(threads))

    # =====================================
    # 5.1.2 解析训练超参数
    # =====================================

    training_config = config["training"]

    # 未显式传入学习率时，使用配置文件中的值
    default_lr = float(training_config["learning_rate"])

    client_lr = default_lr if client_lr is None else client_lr
    server_lr = default_lr if server_lr is None else server_lr

    if client_lr <= 0 or server_lr <= 0:
        raise ValueError(
            "Learning rates must be positive."
        )

    optimizer_name = training_config["optimizer"]
    weight_decay = float(training_config["weight_decay"])
    betas = training_config.get("betas")

    aggregation_config = config.get("aggregation", {})

    aggregation_interval = aggregation_config.get(
        "interval",
        1,
    )

    if (
        isinstance(aggregation_interval, bool)
        or not isinstance(aggregation_interval, int)
        or aggregation_interval < 1
    ):

        raise ValueError(
            "aggregation.interval must be a positive integer."
        )

    # =====================================
    # 5.2 创建独立实验目录
    # =====================================

    output_dir = Path(output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):

        raise FileExistsError(
            f"Experiment output directory is not empty: "
            f"{output_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =====================================
    # 5.3 保存实际实验配置
    # =====================================

    config_path = output_dir / "config.yaml"

    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    # =====================================
    # 5.4 设置数据生成随机种子
    # =====================================

    set_random_seed(seed)

    # =====================================
    # 5.5 生成联邦数据集
    # =====================================

    federated_data = build_federated_datasets(
        config
    )

    num_clients = len(
        federated_data.clients
    )

    if num_clients != config["data"]["num_clients"]:
        raise RuntimeError(
            "Generated client count does not match configuration."
        )

    client_train_loaders = []
    client_probe_loaders = []

    for client_id, bundle in enumerate(
        federated_data.clients
    ):

        # 每个客户端拥有独立的训练数据随机生成器
        generator = torch.Generator()

        generator.manual_seed(
            seed + client_id
        )

        train_loader = DataLoader(
            bundle.train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        # Probe Dataset 保持固定，不打乱
        probe_loader = DataLoader(
            bundle.probe_dataset,
            batch_size=probe_batch_size,
            shuffle=False,
            num_workers=0,
        )

        client_train_loaders.append(
            train_loader
        )

        client_probe_loaders.append(
            probe_loader
        )

    test_loader = None

    if federated_data.test_dataset is not None:

        test_loader = DataLoader(
            federated_data.test_dataset,
            batch_size=probe_batch_size,
            shuffle=False,
            num_workers=0,
        )

    # =====================================
    # 5.6 重置模型初始化随机种子
    # =====================================

    # 这一点非常重要：
    # 不同异构强度的实验使用相同的模型初始参数。
    set_random_seed(seed)

    # =====================================
    # 5.7 创建客户端和服务器模型
    # =====================================

    clients, server = build_federated_models(
        config
    )

    for client in clients:
        client.to(device)

    server.to(device)

    initial_model_state = get_model_states(
        clients,
        server,
    )

    torch.save(
        initial_model_state,
        output_dir / "initial_model_state.pt",
    )

    # =====================================
    # 5.8 创建客户端优化器
    # =====================================

    client_optimizers = []

    for client in clients:

        trainable_parameters = [
            p
            for p in client.parameters()
            if p.requires_grad
        ]

        optimizer = build_optimizer(
            trainable_parameters,
            optimizer_name=optimizer_name,
            learning_rate=client_lr,
            weight_decay=weight_decay,
            betas=betas,
        )

        client_optimizers.append(
            optimizer
        )

    # =====================================
    # 5.9 创建共享服务器优化器
    # =====================================

    server_parameters = [
        p
        for p in server.parameters()
        if p.requires_grad
    ]

    server_optimizer = build_optimizer(
        server_parameters,
        optimizer_name=optimizer_name,
        learning_rate=server_lr,
        weight_decay=weight_decay,
        betas=betas,
    )

    criterion = nn.CrossEntropyLoss()

    # =====================================
    # 5.10 保存实验元数据
    # =====================================

    metadata = {
        "seed": seed,

        "device": str(device),

        "threads": threads,

        "num_rounds": num_rounds,

        "train_batch_size": train_batch_size,

        "probe_batch_size": probe_batch_size,

        "client_lr": client_lr,

        "server_lr": server_lr,

        "record_diagnostics": record_diagnostics,

        "aggregation_interval": aggregation_interval,

        "save_raw_diagnostics": save_raw_diagnostics,

        "patience": patience,

        "min_delta": min_delta,

        "min_rounds": min_rounds,

        "stop_after_round": stop_after_round,

        "stop_after_stage": stop_after_stage,

        "num_clients": num_clients,

        "dataset": federated_data.dataset_name,

        "test_samples": (
            len(federated_data.test_dataset)
            if federated_data.test_dataset is not None
            else 0
        ),

        "heterogeneity": config["data"]["heterogeneity"],

        "torch_version": torch.__version__,

        "numpy_version": np.__version__,
    }

    save_json(
        output_dir / "metadata.json",
        metadata,
    )

    # =====================================
    # 5.11 执行 SplitFedLoRA 多轮训练
    # =====================================

    experiment_result = run_splitfed_experiment(
        clients=clients,

        server=server,

        client_loaders=client_train_loaders,

        client_optimizers=client_optimizers,

        server_optimizer=server_optimizer,

        criterion=criterion,

        num_rounds=num_rounds,

        output_dir=output_dir,

        probe_loaders=client_probe_loaders,

        device=device,

        record_diagnostics=record_diagnostics,

        stop_after_round=stop_after_round,

        stop_after_stage=stop_after_stage,

        max_batches_per_client=max_batches_per_client,

        aggregation_interval=aggregation_interval,

        save_raw_diagnostics=save_raw_diagnostics,

        patience=patience,

        min_delta=min_delta,

        min_rounds=min_rounds,

        test_loader=test_loader,
    )

    # =====================================
    # 5.12 保存最终模型和优化器
    # =====================================

    final_checkpoint = get_model_states(
        clients,
        server,
    )

    final_checkpoint["client_optimizers"] = [
        optimizer.state_dict()
        for optimizer in client_optimizers
    ]

    final_checkpoint["server_optimizer"] = (
        server_optimizer.state_dict()
    )

    torch.save(
        final_checkpoint,
        output_dir / "final_checkpoint.pt",
    )

    # =====================================
    # 5.13 计算实验汇总
    # =====================================

    completed_training = [
        item["training"]
        for item in experiment_result["history"]
        if item["training"] is not None
    ]

    if completed_training:

        final_mean_loss = (
            completed_training[-1]["mean_loss"]
        )

    else:

        final_mean_loss = None

    summary = {
        "seed": seed,

        "heterogeneity": config["data"]["heterogeneity"],

        "aggregation_interval": aggregation_interval,

        "num_clients": num_clients,

        "executed_rounds": (
            experiment_result["executed_rounds"]
        ),

        "completed_rounds": (
            experiment_result["completed_rounds"]
        ),

        "final_mean_loss": final_mean_loss,

        "stopped_at_round": (
            experiment_result["stopped_at_round"]
        ),

        "stopped_at_stage": (
            experiment_result["stopped_at_stage"]
        ),

        "converged": experiment_result["converged"],

        "max_rounds": num_rounds,

        "hit_max_rounds": (
            not experiment_result["converged"]
            and experiment_result["executed_rounds"] >= num_rounds
        ),

        "best_loss": experiment_result["best_loss"],

        "rounds_without_improvement": (
            experiment_result["rounds_without_improvement"]
        ),

        "output_dir": str(output_dir),
    }

    # 保存汇总
    save_json(
        output_dir / "run_summary.json",
        summary,
    )

    return {
        "summary": summary,

        "history": experiment_result["history"],

        "output_dir": str(output_dir),
    }