import torch
import torch.nn as nn


class ClientModel(nn.Module):
    """
    客户端模型。

    输入：
        x: [batch_size, sequence_length, input_dim]

    输出：
        hidden_states: [batch_size, sequence_length, hidden_dim]

    当 sequence_length 不为 None 时，默认启用可学习位置编码，
    用于 CIFAR patch 序列等没有显式位置特征的数据。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        transformer_block: nn.Module,
        sequence_length: int | None = None,
        use_positional_embedding: bool | None = None,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.sequence_length = sequence_length

        if use_positional_embedding is None:
            use_positional_embedding = (
                sequence_length is not None
            )

        self.use_positional_embedding = (
            use_positional_embedding
        )

        # 将原始输入维度映射到 Transformer 隐藏维度
        self.input_projection = nn.Linear(
            input_dim,
            hidden_dim,
        )

        # 客户端侧 Transformer Block
        self.transformer_block = transformer_block

        # 可学习位置编码
        if self.use_positional_embedding:

            if sequence_length is None:
                raise ValueError(
                    "sequence_length is required when "
                    "positional embedding is enabled."
                )

            self.position_embedding = nn.Parameter(
                torch.empty(
                    1,
                    sequence_length,
                    hidden_dim,
                )
            )

            nn.init.trunc_normal_(
                self.position_embedding,
                std=0.02,
            )

        else:

            self.register_parameter(
                "position_embedding",
                None,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                f"Expected input with 3 dimensions [B, L, D], "
                f"but got shape {tuple(x.shape)}"
            )

        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, "
                f"but got {x.shape[-1]}"
            )

        if (
            self.position_embedding is not None
            and x.shape[1] != self.sequence_length
        ):
            raise ValueError(
                f"Expected sequence_length="
                f"{self.sequence_length}, "
                f"but got {x.shape[1]}"
            )

        # [B, L, input_dim] -> [B, L, hidden_dim]
        hidden_states = self.input_projection(x)

        if self.position_embedding is not None:
            hidden_states = (
                hidden_states
                + self.position_embedding
            )

        # 客户端侧特征提取
        hidden_states = self.transformer_block(hidden_states)

        # 返回切分位置的中间表示
        return hidden_states
