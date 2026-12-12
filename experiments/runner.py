import math

from pathlib import Path

import torch.nn as nn

from algorithms.splitfed import train_splitfed_round
from metrics.convergence import ConvergenceTracker
from utils.experiment_logger import ExperimentLogger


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
    save_raw_diagnostics=False,
    patience=None,
    min_delta=0.0,
    min_rounds=1,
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

        # -----------------------------
        # 执行当前 Round
        # -----------------------------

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
        )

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

        "output_dir": str(Path(output_dir)),
    }