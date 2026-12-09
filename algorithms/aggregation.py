import math
from typing import Sequence

import torch
import torch.nn as nn


def aggregate_client_models(
    clients: Sequence[nn.Module],
    sample_counts: Sequence[int | float],
):
    """
    对客户端所有可训练参数执行样本数量加权 FedAvg。

    聚合完成后，将全局参数广播给所有客户端。

    Args:
        clients:
            客户端模型列表。

        sample_counts:
            每个客户端本轮实际参与训练的样本数量。

    Returns:
        聚合统计信息。
    """

    # =====================================
    # 1. 检查输入
    # =====================================

    if len(clients) == 0:
        raise ValueError("At least one client is required.")

    if len(sample_counts) != len(clients):
        raise ValueError(
            "sample_counts length must match clients."
        )

    weights = [float(n) for n in sample_counts]

    if any(
        not math.isfinite(w) or w <= 0
        for w in weights
    ):
        raise ValueError(
            "All sample_counts must be positive finite numbers."
        )

    total_samples = sum(weights)

    normalized_weights = [
        w / total_samples
        for w in weights
    ]

    # =====================================
    # 2. 收集所有客户端的可训练参数
    # =====================================

    client_parameters = []

    for client in clients:

        parameters = {
            name: parameter
            for name, parameter in client.named_parameters()
            if parameter.requires_grad
        }

        client_parameters.append(parameters)

    reference_names = set(client_parameters[0].keys())

    if not reference_names:
        raise ValueError(
            "Clients have no trainable parameters to aggregate."
        )

    # =====================================
    # 3. 检查所有客户端参数结构
    # =====================================

    for parameters in client_parameters[1:]:

        if set(parameters.keys()) != reference_names:
            raise ValueError(
                "Clients must have identical trainable parameter names."
            )

    for name in reference_names:

        reference = client_parameters[0][name]

        for parameters in client_parameters[1:]:

            current = parameters[name]

            if current.shape != reference.shape:
                raise ValueError(
                    f"Parameter shape mismatch: {name}"
                )

            if current.dtype != reference.dtype:
                raise ValueError(
                    f"Parameter dtype mismatch: {name}"
                )

            if current.device != reference.device:
                raise ValueError(
                    f"Parameter device mismatch: {name}"
                )

    # =====================================
    # 4. 计算加权平均并广播
    # =====================================

    parameter_numel = 0

    with torch.no_grad():

        for name in reference_names:

            reference = client_parameters[0][name]

            global_parameter = torch.zeros_like(reference)

            for parameters, weight in zip(
                client_parameters,
                normalized_weights,
            ):

                global_parameter.add_(
                    parameters[name],
                    alpha=weight,
                )

            # 将聚合结果复制给所有客户端
            for parameters in client_parameters:

                parameters[name].copy_(global_parameter)

            parameter_numel += reference.numel()

    # =====================================
    # 5. 返回聚合统计
    # =====================================

    return {
        "num_clients": len(clients),
        "total_samples": total_samples,
        "normalized_weights": normalized_weights,
        "aggregated_parameter_tensors": len(reference_names),
        "aggregated_parameter_numel": parameter_numel,
    }