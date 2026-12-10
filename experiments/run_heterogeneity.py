import copy
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from torch.utils.data import DataLoader

from utils.config import load_config
from data.partition import build_federated_datasets
from models.factory import build_federated_models
from experiments.runner import run_splitfed_experiment


# =========================================
# 1. 实验参数
# =========================================

SEED = 123

HETEROGENEITY_LEVELS = [
    0.0,
    0.2,
    0.4,
    0.6,
    0.8,
    1.0,
]

NUM_ROUNDS = 10

TRAIN_BATCH_SIZE = 16
PROBE_BATCH_SIZE = 16

CLIENT_LR = 0.01
SERVER_LR = 0.01

DEVICE = torch.device("cpu")

RECORD_DIAGNOSTICS = True
SAVE_RAW_DIAGNOSTICS = False


# =========================================
# 2. 随机种子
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
# 3. 数据转换
# =========================================

def to_serializable(value):

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, np.ndarray):
        return value.tolist()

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

    if isinstance(value, np.generic):
        return value.item()

    return value


# =========================================
# 4. 保存模型状态
# =========================================

def get_model_states(clients, server):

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
# 5. 执行单组实验
# =========================================

def run_one_experiment(
    base_config,
    heterogeneity,
    seed,
    output_root,
):

    # -------------------------------------
    # 5.1 创建本组配置
    # -------------------------------------

    config = copy.deepcopy(base_config)

    config["data"]["heterogeneity"] = heterogeneity

    run_dir = (
        output_root
        / f"alpha_{heterogeneity:.1f}"
        / f"seed_{seed}"
    )

    if run_dir.exists():
        raise FileExistsError(
            f"Experiment already exists: {run_dir}"
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("\n" + "=" * 55)

    print(
        f"Experiment: heterogeneity={heterogeneity}, "
        f"seed={seed}"
    )

    print("=" * 55)

    # -------------------------------------
    # 5.2 保存实际使用的配置
    # -------------------------------------

    with open(
        run_dir / "config.yaml",
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    # -------------------------------------
    # 5.3 生成数据
    # -------------------------------------

    set_random_seed(seed)

    federated_data = build_federated_datasets(
        config
    )

    client_train_loaders = []
    client_probe_loaders = []

    for client_id, bundle in enumerate(
        federated_data.clients
    ):

        generator = torch.Generator()

        generator.manual_seed(
            seed + client_id
        )

        train_loader = DataLoader(
            bundle.train_dataset,
            batch_size=TRAIN_BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        probe_loader = DataLoader(
            bundle.probe_dataset,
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

    # -------------------------------------
    # 5.4 记录客户端偏移
    # -------------------------------------

    client_shifts = to_serializable(
        federated_data.client_shifts
    )

    # -------------------------------------
    # 5.5 创建模型
    # -------------------------------------

    # 重置随机种子，确保各组模型初始参数相同
    set_random_seed(seed)

    clients, server = build_federated_models(
        config
    )

    for client in clients:
        client.to(DEVICE)

    server.to(DEVICE)

    # 保存初始模型
    torch.save(
        get_model_states(clients, server),
        run_dir / "initial_model_state.pt",
    )

    # -------------------------------------
    # 5.6 创建优化器
    # -------------------------------------

    client_optimizers = []

    for client in clients:

        parameters = [
            p
            for p in client.parameters()
            if p.requires_grad
        ]

        client_optimizers.append(
            torch.optim.SGD(
                parameters,
                lr=CLIENT_LR,
            )
        )

    server_optimizer = torch.optim.SGD(
        [
            p
            for p in server.parameters()
            if p.requires_grad
        ],
        lr=SERVER_LR,
    )

    criterion = nn.CrossEntropyLoss()

    # -------------------------------------
    # 5.7 保存实验元数据
    # -------------------------------------

    metadata = {
        "heterogeneity": heterogeneity,
        "seed": seed,

        "num_rounds": NUM_ROUNDS,

        "train_batch_size": TRAIN_BATCH_SIZE,
        "probe_batch_size": PROBE_BATCH_SIZE,

        "client_learning_rate": CLIENT_LR,
        "server_learning_rate": SERVER_LR,

        "num_clients": config["data"]["num_clients"],

        "device": str(DEVICE),

        "torch_version": torch.__version__,
        "numpy_version": np.__version__,

        "client_shifts": client_shifts,
    }

    with open(
        run_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # -------------------------------------
    # 5.8 执行训练
    # -------------------------------------

    result = run_splitfed_experiment(
        clients=clients,

        server=server,

        client_loaders=client_train_loaders,

        client_optimizers=client_optimizers,

        server_optimizer=server_optimizer,

        criterion=criterion,

        num_rounds=NUM_ROUNDS,

        output_dir=run_dir,

        probe_loaders=client_probe_loaders,

        device=DEVICE,

        record_diagnostics=RECORD_DIAGNOSTICS,

        stop_after_round=NUM_ROUNDS,

        stop_after_stage="post_aggregation",

        max_batches_per_client=None,

        save_raw_diagnostics=SAVE_RAW_DIAGNOSTICS,
    )

    # -------------------------------------
    # 5.9 保存最终模型
    # -------------------------------------

    final_checkpoint = get_model_states(
        clients,
        server,
    )

    final_checkpoint["client_optimizers"] = [
        opt.state_dict()
        for opt in client_optimizers
    ]

    final_checkpoint["server_optimizer"] = (
        server_optimizer.state_dict()
    )

    torch.save(
        final_checkpoint,
        run_dir / "final_checkpoint.pt",
    )

    # -------------------------------------
    # 5.10 提取本组最终统计
    # -------------------------------------

    final_round = result["history"][-1]

    final_training = final_round["training"]

    print(
        f"Completed rounds: "
        f"{result['completed_rounds']}"
    )

    print(
        f"Final mean loss: "
        f"{final_training['mean_loss']:.6f}"
    )

    return {
        "heterogeneity": heterogeneity,
        "seed": seed,

        "completed_rounds": result["completed_rounds"],

        "final_mean_loss": final_training["mean_loss"],

        "output_dir": str(run_dir),
    }


# =========================================
# 6. 主程序
# =========================================

def main():

    project_root = Path(__file__).resolve().parents[1]

    config_path = (
        project_root
        / "configs"
        / "smoke_test.yaml"
    )

    output_root = (
        project_root
        / "outputs"
        / "heterogeneity_pilot"
    )

    # -------------------------------------
    # 6.1 加载基础配置
    # -------------------------------------

    base_config = load_config(config_path)

    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_root}\n"
            "Remove or rename it before rerunning."
        )

    output_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    # -------------------------------------
    # 6.2 执行六组实验
    # -------------------------------------

    all_results = []

    for alpha in HETEROGENEITY_LEVELS:

        result = run_one_experiment(
            base_config=base_config,
            heterogeneity=alpha,
            seed=SEED,
            output_root=output_root,
        )

        all_results.append(result)

    # -------------------------------------
    # 6.3 保存汇总 CSV
    # -------------------------------------

    summary_path = (
        output_root / "pilot_summary.csv"
    )

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "heterogeneity",
                "seed",
                "completed_rounds",
                "final_mean_loss",
                "output_dir",
            ],
        )

        writer.writeheader()

        writer.writerows(all_results)

    print("\n" + "=" * 55)
    print("All heterogeneity pilot experiments completed.")
    print("=" * 55)

    for result in all_results:

        print(
            f"alpha={result['heterogeneity']:.1f}, "
            f"final_loss={result['final_mean_loss']:.6f}"
        )

    print(
        f"\nSummary saved to: {summary_path}"
    )


if __name__ == "__main__":
    main()