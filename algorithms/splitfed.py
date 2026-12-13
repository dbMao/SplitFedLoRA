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
    stop_after_stage="post_aggregation",
    aggregate_clients=True,
):
    """
    执行一个完整或部分 SplitFedLoRA Round。

    aggregate_clients=False 时只执行本地训练和服务器更新，
    跳过客户端 FedAvg；聚合后诊断快照复用聚合前快照，
    aggregation_change 全为 0，并标记 aggregated=False。

    stop_after_stage 支持：

        round_start:
            记录本轮开始状态后停止。

        pre_aggregation:
            完成本地训练及聚合前诊断后停止。

        post_aggregation:
            完成训练、聚合及聚合后诊断。

    """

    valid_stages = {
        "round_start",
        "pre_aggregation",
        "post_aggregation",
    }

    if stop_after_stage not in valid_stages:
        raise ValueError(
            f"Invalid stop_after_stage: {stop_after_stage}"
        )

    if not isinstance(aggregate_clients, bool):
        raise TypeError(
            "aggregate_clients must be a boolean."
        )

    if (
        stop_after_stage != "post_aggregation"
        and not record_diagnostics
    ):
        raise ValueError(
            "Stopping before aggregation requires diagnostics."
        )

    if record_diagnostics:

        if probe_loaders is None:
            raise ValueError(
                "probe_loaders are required when diagnostics are enabled."
            )

        if len(probe_loaders) != len(clients):
            raise ValueError(
                "probe_loaders length must match clients."
            )

        if diagnostic_criterion is None:
            diagnostic_criterion = criterion

    diagnostics = None

    # =====================================
    # 1. Round Start
    # =====================================

    if record_diagnostics:

        round_start = capture_round_diagnostics(
            clients=clients,
            server=server,
            probe_loaders=probe_loaders,
            criterion=diagnostic_criterion,
            device=device,
        )

        diagnostics = {
            "round_start": round_start,
        }

    else:
        round_start = None

    # 如果要求在 Round Start 后停止
    if stop_after_stage == "round_start":

        return {
            "training": None,
            "aggregation": None,
            "diagnostics": diagnostics,
            "completed": False,
            "stopped_at": "round_start",
            "aggregated": False,
        }

    # =====================================
    # 2. 多客户端激活值拼接训练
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
    # 3. Pre-Aggregation
    # =====================================

    if record_diagnostics:

        pre_aggregation = capture_round_diagnostics(
            clients=clients,
            server=server,
            probe_loaders=probe_loaders,
            criterion=diagnostic_criterion,
            device=device,
        )

        diagnostics["pre_aggregation"] = pre_aggregation

        diagnostics["local_training_change"] = (
            compare_diagnostic_snapshots(
                before=round_start,
                after=pre_aggregation,
            )
        )

    else:
        pre_aggregation = None

    # 如果要求在聚合前停止
    if stop_after_stage == "pre_aggregation":

        return {
            "training": training_stats,
            "aggregation": None,
            "diagnostics": diagnostics,
            "completed": False,
            "stopped_at": "pre_aggregation",
            "aggregated": False,
        }

    # =====================================
    # 3.5 非聚合轮：跳过客户端 FedAvg
    # =====================================

    if not aggregate_clients:

        if record_diagnostics:

            # 没有发生参数聚合，聚合后快照就是聚合前快照。
            # aggregation_change 因此全为 0，并用 aggregated=False 区分。
            post_aggregation = pre_aggregation

            diagnostics["post_aggregation"] = post_aggregation
            diagnostics["aggregated"] = False

            diagnostics["aggregation_change"] = (
                compare_diagnostic_snapshots(
                    before=pre_aggregation,
                    after=post_aggregation,
                )
            )

        return {
            "training": training_stats,
            "aggregation": None,
            "diagnostics": diagnostics,
            "completed": True,
            "stopped_at": "post_aggregation",
            "aggregated": False,
        }

    # =====================================
    # 4. 客户端参数聚合
    # =====================================

    aggregation_stats = aggregate_client_models(
        clients=clients,
        sample_counts=training_stats["client_examples"],
    )

    # =====================================
    # 5. Post-Aggregation
    # =====================================

    if record_diagnostics:

        post_aggregation = capture_round_diagnostics(
            clients=clients,
            server=server,
            probe_loaders=probe_loaders,
            criterion=diagnostic_criterion,
            device=device,
        )

        diagnostics["post_aggregation"] = post_aggregation

        diagnostics["aggregated"] = True

        diagnostics["aggregation_change"] = (
            compare_diagnostic_snapshots(
                before=pre_aggregation,
                after=post_aggregation,
            )
        )

    # =====================================
    # 6. 返回完整结果
    # =====================================

    return {
        "training": training_stats,
        "aggregation": aggregation_stats,
        "diagnostics": diagnostics,
        "completed": True,
        "stopped_at": "post_aggregation",
        "aggregated": True,
    }