import torch
import torch.nn as nn


class ClientModel(nn.Module):
    """
    客户端模型。

    输入：
        x: [batch_size, sequence_length, input_dim]

    输出：
        hidden_states: [batch_size, sequence_length, hidden_dim]
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        transformer_block: nn.Module,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 将原始输入维度映射到 Transformer 隐藏维度
        self.input_projection = nn.Linear(
            input_dim,
            hidden_dim,
        )

        # 客户端侧 Transformer Block
        self.transformer_block = transformer_block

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

        # [B, L, input_dim] -> [B, L, hidden_dim]
        hidden_states = self.input_projection(x)

        # 客户端侧特征提取
        hidden_states = self.transformer_block(hidden_states)

        # 返回切分位置的中间表示
        return hidden_states