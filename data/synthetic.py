import math

import torch
import torch.nn.functional as F


def generate_class_prototypes(
    num_classes: int,
    input_dim: int,
    generator: torch.Generator
) -> torch.Tensor:
    """
    生成不同类别对应的特征原型。

    每个类别拥有一个固定的特征向量。

    Returns
    -------
    Tensor:
        [num_classes, input_dim]
    """

    prototypes = torch.randn(
        num_classes,
        input_dim,
        generator=generator
    )

    # 归一化，避免不同类别原型尺度差异过大
    prototypes = F.normalize(
        prototypes,
        p=2,
        dim=1
    )

    # 统一放大类别信号
    prototypes = prototypes * 2.0

    return prototypes


def generate_client_shifts(
    num_clients: int,
    input_dim: int,
    heterogeneity: float,
    shift_scale: float,
    generator: torch.Generator
) -> torch.Tensor:
    """
    为每个客户端生成不同的特征偏移向量。

    heterogeneity = 0:
        所有客户端的偏移为零。

    heterogeneity = 1:
        使用完整的偏移尺度。

    Returns
    -------
    Tensor:
        [num_clients, input_dim]
    """

    raw_shifts = torch.randn(
        num_clients,
        input_dim,
        generator=generator
    )

    # 去除不同客户端偏移的共同分量
    raw_shifts = (
        raw_shifts
        - raw_shifts.mean(dim=0, keepdim=True)
    )

    # 归一化每个客户端的偏移方向
    norms = torch.norm(
        raw_shifts,
        p=2,
        dim=1,
        keepdim=True
    )

    if torch.any(norms < 1e-8):
        raise RuntimeError(
            "Failed to generate valid client shift vectors."
        )

    directions = raw_shifts / norms

    shifts = (
        directions
        * heterogeneity
        * shift_scale
    )

    return shifts


def generate_position_pattern(
    sequence_length: int,
    input_dim: int
) -> torch.Tensor:
    """
    生成简单的位置特征。

    Returns
    -------
    Tensor:
        [sequence_length, input_dim]
    """

    positions = torch.linspace(
        0.0,
        1.0,
        sequence_length
    ).unsqueeze(1)

    frequencies = (
        torch.arange(input_dim).float() + 1
    ).unsqueeze(0)

    pattern = 0.1 * torch.sin(
        2.0 * math.pi
        * positions
        * frequencies
    )

    return pattern


def generate_synthetic_samples(
    num_samples: int,
    sequence_length: int,
    input_dim: int,
    num_classes: int,
    class_prototypes: torch.Tensor,
    client_shift: torch.Tensor,
    noise_std: float,
    generator: torch.Generator
):
    """
    生成一个客户端的数据集。

    X:
        [num_samples, sequence_length, input_dim]

    y:
        [num_samples]
    """

    # --------------------------------------
    # 1. 生成均衡标签
    # --------------------------------------

    labels = (
        torch.arange(num_samples)
        % num_classes
    )

    # 打乱标签顺序
    permutation = torch.randperm(
        num_samples,
        generator=generator
    )

    labels = labels[permutation]

    # --------------------------------------
    # 2. 取得类别特征原型
    # --------------------------------------

    class_features = class_prototypes[
        labels
    ].unsqueeze(1)

    # [num_samples, 1, input_dim]

    # --------------------------------------
    # 3. 加入客户端特征偏移
    # --------------------------------------

    shift = client_shift.view(
        1, 1, input_dim
    )

    # --------------------------------------
    # 4. 加入序列位置特征
    # --------------------------------------

    position_pattern = generate_position_pattern(
        sequence_length,
        input_dim
    ).unsqueeze(0)

    # [1, sequence_length, input_dim]

    # --------------------------------------
    # 5. 加入随机噪声
    # --------------------------------------

    noise = torch.randn(
        num_samples,
        sequence_length,
        input_dim,
        generator=generator
    )

    noise = noise * noise_std

    # --------------------------------------
    # 6. 合成最终数据
    # --------------------------------------

    features = (
        class_features
        + shift
        + position_pattern
        + noise
    )

    return features.float(), labels.long()