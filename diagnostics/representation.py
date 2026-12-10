import torch


def probe_client_representations(
    clients,
    probe_loaders,
    device="cpu",
):
    """
    统计各客户端产生的中间表示分布。

    对每个客户端：

        X_i = reshape(H_i, [B*L, D])

    计算：

        1. 特征均值
        2. 特征协方差矩阵
        3. 特征方差
        4. 表示均值的 L2 范数
        5. 总方差

    同时计算客户端之间：

        1. 均值向量 L2 距离
        2. 协方差矩阵 Frobenius 距离
        3. 标准化均值距离

    采用流式统计，不保存完整的中间表示数据，
    避免大规模实验时占用过多显存。

    Args:
        clients:
            客户端模型列表。

        probe_loaders:
            每个客户端对应的固定 Probe DataLoader。

        device:
            计算设备。

    Returns:
        representation statistics dictionary.
    """

    num_clients = len(clients)

    # =====================================
    # 1. 检查输入
    # =====================================

    if num_clients == 0:
        raise ValueError(
            "At least one client is required."
        )

    if len(probe_loaders) != num_clients:
        raise ValueError(
            "probe_loaders length must match clients."
        )

    device = torch.device(device)

    # =====================================
    # 2. 保存原始训练模式
    # =====================================

    client_modes = [
        client.training
        for client in clients
    ]

    for client in clients:
        client.eval()

    means = []
    covariances = []
    variances = []

    num_examples = []
    num_tokens = []

    try:

        with torch.no_grad():

            # =====================================
            # 3. 逐客户端统计中间表示
            # =====================================

            for client, loader in zip(
                clients,
                probe_loaders,
            ):

                feature_sum = None
                feature_outer_sum = None

                example_count = 0
                token_count = 0

                hidden_dim = None

                for batch in loader:

                    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                        raise ValueError(
                            "Each batch must contain (inputs, labels)."
                        )

                    x, labels = batch[0], batch[1]

                    x = x.to(device)

                    # 客户端前向传播
                    hidden_states = client(x)

                    if hidden_states.ndim != 3:
                        raise ValueError(
                            "Expected hidden states with shape [B, L, D]."
                        )

                    current_hidden_dim = hidden_states.shape[-1]

                    if hidden_dim is None:
                        hidden_dim = current_hidden_dim

                        feature_sum = torch.zeros(
                            hidden_dim,
                            dtype=torch.float64,
                            device=device,
                        )

                        feature_outer_sum = torch.zeros(
                            hidden_dim,
                            hidden_dim,
                            dtype=torch.float64,
                            device=device,
                        )

                    elif hidden_dim != current_hidden_dim:
                        raise ValueError(
                            "Hidden dimension changed within one client."
                        )

                    # [B, L, D] -> [B*L, D]
                    tokens = hidden_states.reshape(
                        -1,
                        hidden_dim,
                    ).to(torch.float64)

                    if not torch.isfinite(tokens).all():
                        raise ValueError(
                            "Non-finite intermediate representations detected."
                        )

                    # 统计特征向量之和
                    feature_sum += tokens.sum(dim=0)

                    # 统计二阶矩
                    feature_outer_sum += (
                        tokens.T @ tokens
                    )

                    token_count += tokens.shape[0]

                    example_count += labels.shape[0]

                # =====================================
                # 4. 检查数据有效性
                # =====================================

                if token_count < 2:
                    raise ValueError(
                        "At least two representation vectors are required "
                        "to calculate covariance."
                    )

                # =====================================
                # 5. 计算均值
                # =====================================

                mean = feature_sum / token_count

                # =====================================
                # 6. 计算样本协方差矩阵
                # =====================================

                centered_outer_sum = (
                    feature_outer_sum
                    - token_count * torch.outer(mean, mean)
                )

                covariance = (
                    centered_outer_sum
                    / (token_count - 1)
                )

                # 数值误差下确保矩阵对称
                covariance = (
                    covariance + covariance.T
                ) / 2

                # 各维度方差
                variance = covariance.diagonal().clamp_min(0)

                means.append(mean)
                covariances.append(covariance)
                variances.append(variance)

                num_examples.append(example_count)
                num_tokens.append(token_count)

    finally:

        # =====================================
        # 7. 恢复模型原来的训练模式
        # =====================================

        for client, was_training in zip(
            clients,
            client_modes,
        ):
            client.train(was_training)

    # =====================================
    # 8. 整理统计结果
    # =====================================

    means = torch.stack(means, dim=0).cpu()

    covariances = torch.stack(
        covariances,
        dim=0,
    ).cpu()

    variances = torch.stack(
        variances,
        dim=0,
    ).cpu()

    # =====================================
    # 9. 计算客户端均值距离
    # =====================================

    mean_distance = torch.cdist(
        means,
        means,
        p=2,
    )

    # =====================================
    # 10. 计算客户端协方差 Frobenius 距离
    # =====================================

    covariance_difference = (
        covariances[:, None, :, :]
        - covariances[None, :, :, :]
    )

    covariance_distance = torch.linalg.matrix_norm(
        covariance_difference,
        ord="fro",
        dim=(-2, -1),
    )

    # =====================================
    # 11. 计算标准化均值距离
    # =====================================

    total_variance = variances.sum(dim=1)

    variance_scale = torch.sqrt(
        (
            total_variance[:, None]
            + total_variance[None, :]
        ) / 2
    ).clamp_min(1e-12)

    normalized_mean_distance = (
        mean_distance / variance_scale
    )

    # =====================================
    # 12. 返回所有统计结果
    # =====================================

    return {
        "means": means,

        "variances": variances,

        "covariances": covariances,

        "mean_l2_distance": mean_distance,

        "covariance_frobenius_distance": (
            covariance_distance
        ),

        "normalized_mean_distance": (
            normalized_mean_distance
        ),

        "mean_norm": torch.linalg.vector_norm(
            means,
            dim=1,
        ),

        "total_variance": total_variance,

        "num_examples": num_examples,

        "num_tokens": num_tokens,
    }