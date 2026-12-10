import torch
import torch.nn.functional as F

from diagnostics.gradient import (
    probe_server_lora_gradients,
)

from diagnostics.representation import (
    probe_client_representations,
)


def capture_round_diagnostics(
    clients,
    server,
    probe_loaders,
    criterion,
    device="cpu",
):
    """
    在当前模型参数状态下，同时记录：

    1. 客户端中间表示分布
    2. 服务器侧 LoRA 梯度

    注意：
        本函数不修改任何模型参数。
        梯度探测和表示探测均不执行 optimizer.step()。
    """

    representation = probe_client_representations(
        clients=clients,
        probe_loaders=probe_loaders,
        device=device,
    )

    gradient = probe_server_lora_gradients(
        clients=clients,
        server=server,
        probe_loaders=probe_loaders,
        criterion=criterion,
        device=device,
    )

    return {
        "representation": representation,
        "gradient": gradient,
    }


def compare_diagnostic_snapshots(
    before,
    after,
):
    """
    比较客户端聚合前后的诊断结果。

    before:
        聚合前的诊断快照。

    after:
        聚合后的诊断快照。

    Returns:
        表示统计变化、梯度变化和方向变化。
    """

    # =====================================
    # 1. 获取表示统计量
    # =====================================

    rep_before = before["representation"]
    rep_after = after["representation"]

    # 检查客户端数量是否一致
    if rep_before["means"].shape != rep_after["means"].shape:
        raise ValueError(
            "Client representation dimensions do not match."
        )

    # 均值向量变化
    mean_shift = torch.linalg.vector_norm(
        rep_after["means"] - rep_before["means"],
        ord=2,
        dim=1,
    )

    # 方差向量变化
    variance_shift = torch.linalg.vector_norm(
        rep_after["variances"] - rep_before["variances"],
        ord=2,
        dim=1,
    )

    # 协方差矩阵变化
    covariance_shift = torch.linalg.matrix_norm(
        rep_after["covariances"] - rep_before["covariances"],
        ord="fro",
        dim=(-2, -1),
    )

    # 客户端间表示均值距离变化
    pairwise_mean_distance_change = (
        rep_after["mean_l2_distance"]
        - rep_before["mean_l2_distance"]
    )

    # 客户端间协方差距离变化
    pairwise_covariance_distance_change = (
        rep_after["covariance_frobenius_distance"]
        - rep_before["covariance_frobenius_distance"]
    )

    # =====================================
    # 2. 获取梯度统计量
    # =====================================

    grad_before = before["gradient"]
    grad_after = after["gradient"]

    gradients_before = torch.stack(
        grad_before["gradient_vectors"],
        dim=0,
    )

    gradients_after = torch.stack(
        grad_after["gradient_vectors"],
        dim=0,
    )

    if gradients_before.shape != gradients_after.shape:
        raise ValueError(
            "Gradient dimensions do not match."
        )

    # 梯度向量变化
    gradient_shift = torch.linalg.vector_norm(
        gradients_after - gradients_before,
        ord=2,
        dim=1,
    )

    # 聚合前后梯度方向相似度
    normalized_before = F.normalize(
        gradients_before,
        p=2,
        dim=1,
        eps=1e-12,
    )

    normalized_after = F.normalize(
        gradients_after,
        p=2,
        dim=1,
        eps=1e-12,
    )

    gradient_direction_similarity = (
        normalized_before * normalized_after
    ).sum(dim=1)

    # 梯度范数变化
    gradient_norm_change = (
        grad_after["gradient_norms"]
        - grad_before["gradient_norms"]
    )

    # 客户端之间的梯度一致性变化
    gradient_cosine_change = (
        grad_after["cosine_similarity"]
        - grad_before["cosine_similarity"]
    )

    # =====================================
    # 3. 返回比较结果
    # =====================================

    return {
        "mean_shift": mean_shift,

        "variance_shift": variance_shift,

        "covariance_shift": covariance_shift,

        "pairwise_mean_distance_change": (
            pairwise_mean_distance_change
        ),

        "pairwise_covariance_distance_change": (
            pairwise_covariance_distance_change
        ),

        "gradient_shift": gradient_shift,

        "gradient_direction_similarity": (
            gradient_direction_similarity
        ),

        "gradient_norm_change": gradient_norm_change,

        "gradient_cosine_change": gradient_cosine_change,
    }