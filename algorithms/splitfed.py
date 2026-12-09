from typing import Sequence

import torch.nn as nn
from torch.optim import Optimizer

from algorithms.federated_split import train_federated_round
from algorithms.aggregation import aggregate_client_models


def train_splitfed_round(
    clients: Sequence[nn.Module],
    server: nn.Module,
    client_loaders: Sequence,
    client_optimizers: Sequence[Optimizer],
    server_optimizer: Optimizer,
    criterion: nn.Module,
    device="cpu",
    max_batches_per_client=None,
):
    """
    执行一个完整的 SplitFedLoRA 联邦训练轮次。

    阶段一：
        所有客户端依次进行 Split Learning 本地训练。

    阶段二：
        对客户端所有可训练参数执行样本数量加权 FedAvg，
        并将聚合结果广播给所有客户端。

    注意：
        服务器是共享模型，不参与客户端参数聚合。
    """

    # =====================================
    # 1. 多客户端本地训练
    # =====================================

    training_stats = train_federated_round(
        clients=clients,
        server=server,
        client_loaders=client_loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=criterion,
        device=device,
        max_batches_per_client=max_batches_per_client,
    )

    # =====================================
    # 2. 客户端参数聚合
    # =====================================

    aggregation_stats = aggregate_client_models(
        clients=clients,

        # 使用每个客户端本轮实际参与训练的样本数
        sample_counts=training_stats["client_examples"],
    )

    # =====================================
    # 3. 返回本轮统计信息
    # =====================================

    return {
        "training": training_stats,
        "aggregation": aggregation_stats,
    }