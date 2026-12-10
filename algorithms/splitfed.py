from typing import Sequence

import torch.nn as nn
from torch.optim import Optimizer

from algorithms.federated_split import train_federated_round
from algorithms.aggregation import aggregate_client_models

from diagnostics.adaptation import (
    capture_round_diagnostics,
    compare_diagnostic_snapshots,
)


def train_splitfed_round(
    clients: Sequence[nn.Module],
    server: nn.Module,
    client_loaders: Sequence,
    client_optimizers: Sequence[Optimizer],
    server_optimizer: Optimizer,
    criterion: nn.Module,
    device="cpu",
    max_batches_per_client=None,
    record_diagnostics=False,
    probe_loaders=None,
    diagnostic_criterion=None,
):
    """
    执行一个完整的 SplitFedLoRA 联邦训练轮次。

    训练机制：
        1. 可选：记录 Round Start 状态。
        2. 多客户端激活值拼接式 Split Learning。
        3. 可选：记录 Pre-Aggregation 状态。
        4. 客户端参数 FedAvg。
        5. 可选：记录 Post-Aggregation 状态。

    Returns:
        training:
            本轮训练统计。

        aggregation:
            本轮聚合统计。

        diagnostics:
            可选的三个阶段诊断结果。
    """

    # =====================================
    # 1. 检查诊断配置
    # =====================================

    if record_diagnostics:

        if probe_loaders is None:
            raise ValueError(
                "probe_loaders are required when "
                "record_diagnostics=True."
            )

        if len(probe_loaders) != len(clients):
            raise ValueError(
                "probe_loaders length must match clients."
            )

        if diagnostic_criterion is None:
            diagnostic_criterion = criterion

    diagnostics = None

    # =====================================
    # 2. Round Start 诊断
    # =====================================

    if record_diagnostics:

        round_start = capture_round_diagnostics(
            clients=clients,
            server=server,
            probe_loaders=probe_loaders,
            criterion=diagnostic_criterion,
            device=device,
        )

    # =====================================
    # 3. 多客户端激活值拼接训练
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
    # 4. Pre-Aggregation 诊断
    # =====================================

    if record_diagnostics:

        pre_aggregation = capture_round_diagnostics(
            clients=clients,
            server=server,
            probe_loaders=probe_loaders,
            criterion=diagnostic_criterion,
            device=device,
        )

    # =====================================
    # 5. 客户端参数聚合
    # =====================================

    aggregation_stats = aggregate_client_models(
        clients=clients,
        sample_counts=training_stats["client_examples"],
    )

    # =====================================
    # 6. Post-Aggregation 诊断
    # =====================================

    if record_diagnostics:

        post_aggregation = capture_round_diagnostics(
            clients=clients,
            server=server,
            probe_loaders=probe_loaders,
            criterion=diagnostic_criterion,
            device=device,
        )

        # 本地训练期间的整体变化
        local_training_change = (
            compare_diagnostic_snapshots(
                before=round_start,
                after=pre_aggregation,
            )
        )

        # 客户端参数聚合造成的变化
        aggregation_change = (
            compare_diagnostic_snapshots(
                before=pre_aggregation,
                after=post_aggregation,
            )
        )

        diagnostics = {
            "round_start": round_start,

            "pre_aggregation": pre_aggregation,

            "post_aggregation": post_aggregation,

            "local_training_change": local_training_change,

            "aggregation_change": aggregation_change,
        }

    # =====================================
    # 7. 返回完整 Round 结果
    # =====================================

    return {
        "training": training_stats,

        "aggregation": aggregation_stats,

        "diagnostics": diagnostics,
    }