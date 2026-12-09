import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    带 LoRA Adapter 的线性层。

    原始线性变换：
        y = xW^T + b

    LoRA：
        y = xW^T + b + (alpha/r) * xA^TB^T

    其中：
        A: [rank, in_features]
        B: [out_features, rank]

    默认冻结原始权重，只训练 LoRA A/B。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
        bias: bool = True
    ):

        super().__init__()

        # ----------------------------------
        # 1. 参数合法性检查
        # ----------------------------------

        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                "in_features and out_features must be positive."
            )

        if rank <= 0:
            raise ValueError(
                "rank must be positive."
            )

        if rank > min(in_features, out_features):
            raise ValueError(
                "rank cannot exceed min(in_features, out_features)."
            )

        if alpha < 0:
            raise ValueError(
                "alpha must be non-negative."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropout must be in [0, 1)."
            )

        self.in_features = in_features
        self.out_features = out_features

        self.rank = rank
        self.alpha = alpha

        self.scaling = alpha / rank

        # ----------------------------------
        # 2. 创建原始线性层
        # ----------------------------------

        self.base_layer = nn.Linear(
            in_features,
            out_features,
            bias=bias
        )

        # 冻结原始模型权重
        self.base_layer.requires_grad_(False)

        # ----------------------------------
        # 3. 创建 LoRA A/B 矩阵
        # ----------------------------------

        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                in_features
            )
        )

        self.lora_B = nn.Parameter(
            torch.zeros(
                out_features,
                rank
            )
        )

        # A 使用 Kaiming 初始化
        nn.init.kaiming_uniform_(
            self.lora_A,
            a=math.sqrt(5)
        )

        # B 初始化为零
        nn.init.zeros_(
            self.lora_B
        )

        # ----------------------------------
        # 4. LoRA Dropout
        # ----------------------------------

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        # ----------------------------------
        # 原始线性层
        # ----------------------------------

        result = self.base_layer(x)

        # ----------------------------------
        # LoRA 分支
        # ----------------------------------

        lora_input = self.dropout(x)

        # x A^T
        low_rank = F.linear(
            lora_input,
            self.lora_A
        )

        # (x A^T) B^T
        lora_output = F.linear(
            low_rank,
            self.lora_B
        )

        # ----------------------------------
        # 合并输出
        # ----------------------------------

        return result + self.scaling * lora_output

    def lora_parameters(self):
        """
        返回 LoRA 可训练参数。
        """

        return [
            self.lora_A,
            self.lora_B
        ]

    def delta_weight(self):
        """
        返回当前 LoRA 对原始权重产生的增量矩阵。

        Delta W = scaling * B @ A
        """

        return (
            self.scaling
            * (self.lora_B @ self.lora_A)
        )

    def extra_repr(self):

        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"rank={self.rank}, "
            f"alpha={self.alpha}"
        )