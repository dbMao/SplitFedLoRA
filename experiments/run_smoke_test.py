import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from utils.config import load_config

from data.partition import build_federated_datasets

from models.factory import build_federated_models

from experiments.runner import run_splitfed_experiment


# =========================================
# 1. 实验基础配置
# =========================================

SEED = 123

DEVICE = torch.device("cpu")

NUM_ROUNDS = 2

TRAIN_BATCH_SIZE = 16

PROBE_BATCH_SIZE = 16

CLIENT_LR = 0.01

SERVER_LR = 0.01

RECORD_DIAGNOSTICS = True

SAVE_RAW_DIAGNOSTICS = False

STOP_AFTER_ROUND = 2

STOP_AFTER_STAGE = "post_aggregation"


# =========================================
# 2. 设置随机种子
# =========================================

def set_random_seed(seed):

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
# 3. 主实验程序
# =========================================

def main():

    project_root = Path(__file__).resolve().parents[1]

    config_path = (
        project_root
        / "configs"
        / "smoke_test.yaml"
    )

    output_dir = (
        project_root
        / "outputs"
        / "smoke_test"
    )

    # -----------------------------
    # 检查配置文件
    # -----------------------------

    if not config_path.exists():

        raise FileNotFoundError(
            f"Config not found: {config_path}"
        )

    config = load_config(config_path)

    set_random_seed(SEED)

    # -----------------------------
    # 检查输出目录
    # -----------------------------

    if output_dir.exists():

        raise FileExistsError(
            f"Output directory already exists: {output_dir}\n"
            "Please rename or remove this directory before rerunning."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------
    # 保存配置文件
    # -----------------------------

    shutil.copy2(
        config_path,
        output_dir / "config.yaml",
    )

    # =====================================
    # 4. 生成联邦数据集
    # =====================================

    print("\n[1/5] Building federated datasets...")

    federated_data = build_federated_datasets(config)

    num_clients = len(
        federated_data.clients
    )

    assert num_clients == config["data"]["num_clients"]

    client_train_loaders = []

    client_probe_loaders = []

    for client_id, client_bundle in enumerate(
        federated_data.clients
    ):

        # 每个客户端独立的 DataLoader 随机生成器
        generator = torch.Generator()

        generator.manual_seed(
            SEED + client_id
        )

        train_loader = DataLoader(
            client_bundle.train_dataset,
            batch_size=TRAIN_BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        # Probe 数据固定，不打乱
        probe_loader = DataLoader(
            client_bundle.probe_dataset,
            batch_size=PROBE_BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        client_train_loaders.append(
            train_loader
        )

        client_probe_loaders.append(
            probe_loader
        )

        print(
            f"Client {client_id}: "
            f"train={len(client_bundle.train_dataset)}, "
            f"probe={len(client_bundle.probe_dataset)}"
        )

    # =====================================
    # 5. 创建模型
    # =====================================

    print("\n[2/5] Building federated models...")

    clients, server = build_federated_models(
        config
    )

    for client in clients:
        client.to(DEVICE)

    server.to(DEVICE)

    # 保存初始模型参数
    initial_state = {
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

    torch.save(
        initial_state,
        output_dir / "initial_model_state.pt",
    )

    # =====================================
    # 6. 创建优化器
    # =====================================

    print("\n[3/5] Creating optimizers...")

    client_optimizers = []

    for client in clients:

        trainable_parameters = [
            p
            for p in client.parameters()
            if p.requires_grad
        ]

        optimizer = torch.optim.SGD(
            trainable_parameters,
            lr=CLIENT_LR,
        )

        client_optimizers.append(
            optimizer
        )

    server_parameters = [
        p
        for p in server.parameters()
        if p.requires_grad
    ]

    server_optimizer = torch.optim.SGD(
        server_parameters,
        lr=SERVER_LR,
    )

    criterion = nn.CrossEntropyLoss()

    # =====================================
    # 7. 保存实验元数据
    # =====================================

    metadata = {
        "seed": SEED,

        "device": str(DEVICE),

        "num_rounds": NUM_ROUNDS,

        "train_batch_size": TRAIN_BATCH_SIZE,

        "probe_batch_size": PROBE_BATCH_SIZE,

        "client_learning_rate": CLIENT_LR,

        "server_learning_rate": SERVER_LR,

        "record_diagnostics": RECORD_DIAGNOSTICS,

        "save_raw_diagnostics": SAVE_RAW_DIAGNOSTICS,

        "stop_after_round": STOP_AFTER_ROUND,

        "stop_after_stage": STOP_AFTER_STAGE,

        "heterogeneity": config["data"]["heterogeneity"],

        "num_clients": num_clients,

        "torch_version": torch.__version__,

        "numpy_version": np.__version__,
    }

    with open(
        output_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # =====================================
    # 8. 正式运行
    # =====================================

    print("\n[4/5] Starting SplitFedLoRA experiment...")

    result = run_splitfed_experiment(
        clients=clients,

        server=server,

        client_loaders=client_train_loaders,

        client_optimizers=client_optimizers,

        server_optimizer=server_optimizer,

        criterion=criterion,

        num_rounds=NUM_ROUNDS,

        output_dir=output_dir,

        probe_loaders=client_probe_loaders,

        device=DEVICE,

        record_diagnostics=RECORD_DIAGNOSTICS,

        stop_after_round=STOP_AFTER_ROUND,

        stop_after_stage=STOP_AFTER_STAGE,

        max_batches_per_client=None,

        save_raw_diagnostics=SAVE_RAW_DIAGNOSTICS,
    )

    # =====================================
    # 9. 输出实验结果
    # =====================================

    print("\n[5/5] Experiment completed.")

    print(
        f"Executed rounds: {result['executed_rounds']}"
    )

    print(
        f"Completed rounds: {result['completed_rounds']}"
    )

    print(
        f"Stopped at round: {result['stopped_at_round']}"
    )

    print(
        f"Stopped at stage: {result['stopped_at_stage']}"
    )

    print(
        f"Output directory: {result['output_dir']}"
    )


if __name__ == "__main__":
    main()