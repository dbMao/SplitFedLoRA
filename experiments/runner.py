import math

from pathlib import Path

import torch
import torch.nn as nn

from algorithms.splitfed import train_splitfed_round
from metrics.convergence import ConvergenceTracker

from metrics.evaluation import evaluate_splitfed

from metrics.trajectory import (
    cosine_similarity,
    flatten_trainable_parameters,
    mean_client_cosine,
)

from utils.experiment_logger import ExperimentLogger


def _extract_gradient_vectors(snapshot):
    """
    从诊断快照中取出逐客户端的服务器梯度向量。
    """

    if not isinstance(snapshot, dict):
        return None

    gradient = snapshot.get("gradient")

    if not isinstance(gradient, dict):
        return None

    vectors = gradient.get("gradient_vectors")

    if not vectors:
        return None

    return [
        vector.detach().cpu()
        for vector in vectors
    ]


VALID_STOP_STAGES = {
    "round_start",
    "pre_aggregation",
    "post_aggregation",
}


def run_splitfed_experiment(
    clients,
    server,
    client_loaders,
    client_optimizers,
    server_optimizer,
    criterion,
    num_rounds,
    output_dir,
    probe_loaders=None,
    device="cpu",
    record_diagnostics=True,
    stop_after_round=None,
    stop_after_stage="post_aggregation",
    max_batches_per_client=None,
    aggregation_interval=1,
    save_raw_diagnostics=False,
    patience=None,
    min_delta=0.0,
    min_rounds=1,

    test_loader=None,
):
    """
    执行多轮 SplitFedLoRA 实验。

    支持：

        1. 指定最大训练轮数。
        2. 指定停止 Round。
        3. 指定 Round 内停止阶段。
        4. 每轮自动保存 CSV 和 JSONL。
        5. 可选保存原始诊断 Tensor。

    Args:
        num_rounds:
            最大训练轮数。

        stop_after_round:
            指定在哪个 Round 停止。
            None 表示运行至 num_rounds。

        stop_after_stage:
            round_start / pre_aggregation / post_aggregation。

        output_dir:
            实验结果保存目录。

        patience:
            连续多少轮没有有效改善后提前停止。
            None 表示不启用收敛早停。

        min_delta:
            判定为有效改善所需的最小损失下降量。

        min_rounds:
            允许早停前至少完成的轮数。

        test_loader:
            全局测试集 DataLoader。为 None 时不评估。

    """

    # =====================================
    # 1. 参数检查
    # =====================================

    if num_rounds < 1:
        raise ValueError(
            "num_rounds must be >= 1."
        )

    if stop_after_round is None:

        target_stop_round = num_rounds

    else:

        target_stop_round = stop_after_round

    if not 1 <= target_stop_round <= num_rounds:

        raise ValueError(
            "stop_after_round must be between 1 and num_rounds."
        )

    if stop_after_stage not in VALID_STOP_STAGES:

        raise ValueError(
            f"Invalid stop_after_stage: {stop_after_stage}"
        )

    if (
        stop_after_stage != "post_aggregation"
        and not record_diagnostics
    ):

        raise ValueError(
            "Intermediate stopping requires diagnostics."
        )

    if record_diagnostics:

        if probe_loaders is None:

            raise ValueError(
                "probe_loaders are required for diagnostics."
            )

    if min_rounds < 1:

        raise ValueError(
            "min_rounds must be >= 1."
        )

    if (
        isinstance(aggregation_interval, bool)
        or not isinstance(aggregation_interval, int)
        or aggregation_interval < 1
    ):

        raise ValueError(
            "aggregation_interval must be a positive integer."
        )

    convergence_tracker = None

    if patience is not None:

        convergence_tracker = ConvergenceTracker(
            patience=patience,
            min_delta=min_delta,
        )

    # =====================================
    # 2. 初始化日志管理器
    # =====================================

    logger = ExperimentLogger(
        output_dir=output_dir,
        save_raw_diagnostics=save_raw_diagnostics,
    )

    history = []

    converged = False

    # 跨轮轨迹状态
    previous_server_update = None
    previous_post_gradients = None
    previous_aggregated = None

    # =====================================
    # 3. 执行多轮训练
    # =====================================

    for round_index in range(
        1,
        num_rounds + 1,
    ):

        # 只有目标停止轮次使用指定停止阶段
        if round_index == target_stop_round:

            current_stop_stage = stop_after_stage

        else:

            current_stop_stage = "post_aggregation"

        # 客户端每 aggregation_interval 轮聚合一次；
        # 非聚合轮只做本地训练和服务器更新。
        should_aggregate = (
            round_index % aggregation_interval == 0
        )

        # -----------------------------
        # 执行当前 Round
        # -----------------------------

        server_before = flatten_trainable_parameters(
            server
        )

        result = train_splitfed_round(
            clients=clients,
            server=server,
            client_loaders=client_loaders,
            client_optimizers=client_optimizers,
            server_optimizer=server_optimizer,
            criterion=criterion,
            device=device,
            max_batches_per_client=max_batches_per_client,
            record_diagnostics=record_diagnostics,
            probe_loaders=probe_loaders,
            stop_after_stage=current_stop_stage,
            aggregate_clients=should_aggregate,
        )

        # -----------------------------
        # 记录服务器更新轨迹
        # -----------------------------

        server_after = flatten_trainable_parameters(
            server
        )

        server_update = server_after - server_before

        trajectory = {
            "previous_aggregated": previous_aggregated,

            "server_update_norm": float(
                torch.linalg.vector_norm(server_update)
            ),

            "server_update_similarity": (
                cosine_similarity(
                    server_update,
                    previous_server_update,
                )
                if previous_server_update is not None
                else None
            ),

            "post_to_next_pre_similarity": None,
        }

        previous_server_update = server_update

        # 仅供下一轮判断 round_start 是否来自聚合后状态
        previous_aggregated = should_aggregate

        if (
            record_diagnostics
            and result.get("diagnostics") is not None
        ):

            diagnostics = result["diagnostics"]

            pre_gradients = _extract_gradient_vectors(
                diagnostics.get("pre_aggregation")
            )

            post_gradients = _extract_gradient_vectors(
                diagnostics.get("post_aggregation")
            )

            if (
                pre_gradients is not None
                and previous_post_gradients is not None
            ):

                trajectory[
                    "post_to_next_pre_similarity"
                ] = mean_client_cosine(
                    previous_post_gradients,
                    pre_gradients,
                )

            previous_post_gradients = post_gradients

        result["trajectory"] = trajectory

        # -----------------------------
        # 全局测试集评估
        # -----------------------------

        evaluation = None

        if (
            test_loader is not None
            and result["training"] is not None
        ):

            evaluation = evaluate_splitfed(
                client=clients[0],
                server=server,
                loader=test_loader,
                criterion=criterion,
                device=device,
            )

        result["evaluation"] = evaluation

        # -----------------------------
        # 保存当前 Round
        # -----------------------------

        logger.log_round(
            round_index=round_index,
            result=result,
        )

        # -----------------------------
        # 保存轻量级运行记录
        # -----------------------------

        history.append({
            "round": round_index,

            "completed": result["completed"],

            "stopped_at": result["stopped_at"],

            "training": result["training"],

            "aggregation": result["aggregation"],

            "aggregated": result.get("aggregated"),

            "trajectory": result["trajectory"],

            "evaluation": result["evaluation"],
        })

        # -----------------------------
        # 收敛早停
        # -----------------------------

        if (
            convergence_tracker is not None
            and result["training"] is not None
        ):

            should_stop = convergence_tracker.update(
                result["training"]["mean_loss"]
            )

            if (
                should_stop
                and round_index >= min_rounds
            ):

                converged = True

                break

        # -----------------------------
        # 判断是否停止
        # -----------------------------

        if round_index == target_stop_round:

            break

    # =====================================
    # 4. 返回实验结果
    # =====================================

    completed_rounds = sum(
        item["completed"]
        for item in history
    )

    return {
        "history": history,

        "completed_rounds": completed_rounds,

        "executed_rounds": len(history),

        "stopped_at_round": history[-1]["round"],

        "stopped_at_stage": history[-1]["stopped_at"],

        "converged": converged,

        "best_loss": (
            convergence_tracker.best_loss
            if (
                convergence_tracker is not None
                and math.isfinite(
                    convergence_tracker.best_loss
                )
            )
            else None
        ),

        "rounds_without_improvement": (
            convergence_tracker.rounds_without_improvement
            if convergence_tracker is not None
            else None
        ),

        "evaluation": history[-1].get("evaluation"),

        "output_dir": str(Path(output_dir)),
    }