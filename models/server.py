import torch
import torch.nn as nn


class ServerModel(nn.Module):
    """
    服务器模型。

    输入：
        hidden_states: [batch_size, sequence_length, hidden_dim]

    输出：
        logits: [batch_size, num_classes]
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        transformer_block: nn.Module,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # 服务器侧 Transformer Block
        self.transformer_block = transformer_block

        # 分类头
        self.classifier = nn.Linear(
            hidden_dim,
            num_classes,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:

        if hidden_states.ndim != 3:
            raise ValueError(
                f"Expected hidden_states with 3 dimensions [B, L, D], "
                f"but got shape {tuple(hidden_states.shape)}"
            )

        if hidden_states.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden_dim={self.hidden_dim}, "
                f"but got {hidden_states.shape[-1]}"
            )

        # 服务器侧特征提取
        hidden_states = self.transformer_block(hidden_states)

        # 沿序列维度进行平均池化
        pooled = hidden_states.mean(dim=1)

        # 输出分类结果
        logits = self.classifier(pooled)

        return logits