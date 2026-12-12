import math

import torch
import torch.nn as nn

from models.lora import LoRALinear


class MultiHeadSelfAttention(nn.Module):
    """
    多头自注意力模块。

    Q、V 使用 LoRA。
    K、Output 使用普通冻结线性层。
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        lora_rank: int,
        lora_alpha: float,
        lora_dropout: float,
        dropout: float
    ):

        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError(
                "hidden_dim must be divisible by num_heads."
            )

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.head_dim = hidden_dim // num_heads

        # ----------------------------------
        # 1. Q/K/V/O 投影
        # ----------------------------------

        self.q_proj = LoRALinear(
            hidden_dim,
            hidden_dim,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout
        )

        self.k_proj = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        self.v_proj = LoRALinear(
            hidden_dim,
            hidden_dim,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout
        )

        self.out_proj = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        # K/O 不参与训练
        self.k_proj.requires_grad_(False)

        self.out_proj.requires_grad_(False)

        # ----------------------------------
        # 2. Dropout
        # ----------------------------------

        self.attention_dropout = nn.Dropout(
            dropout
        )

        self.output_dropout = nn.Dropout(
            dropout
        )

    def split_heads(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        [B, L, D]
        ->
        [B, H, L, D/H]
        """

        batch_size, seq_length, hidden_dim = x.shape

        x = x.view(
            batch_size,
            seq_length,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                "Attention input must have shape [B, L, D]."
            )

        batch_size, seq_length, hidden_dim = x.shape

        if hidden_dim != self.hidden_dim:
            raise ValueError(
                f"Expected hidden_dim={self.hidden_dim}, "
                f"got {hidden_dim}."
            )

        # ----------------------------------
        # 1. 计算 Q/K/V
        # ----------------------------------

        q = self.q_proj(x)

        k = self.k_proj(x)

        v = self.v_proj(x)

        # ----------------------------------
        # 2. 拆分多头
        # ----------------------------------

        q = self.split_heads(q)

        k = self.split_heads(k)

        v = self.split_heads(v)

        # 形状：
        # [B, H, L, head_dim]

        # ----------------------------------
        # 3. 计算注意力分数
        # ----------------------------------

        scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        )

        scores = scores / math.sqrt(
            self.head_dim
        )

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        attention_weights = self.attention_dropout(
            attention_weights
        )

        # ----------------------------------
        # 4. 加权求和
        # ----------------------------------

        context = torch.matmul(
            attention_weights,
            v
        )

        # [B, H, L, head_dim]

        # ----------------------------------
        # 5. 合并多头
        # ----------------------------------

        context = context.transpose(
            1, 2
        ).contiguous()

        context = context.view(
            batch_size,
            seq_length,
            hidden_dim
        )

        # ----------------------------------
        # 6. 输出投影
        # ----------------------------------

        output = self.out_proj(
            context
        )

        return self.output_dropout(output)

    def lora_parameters(self):

        return (
            self.q_proj.lora_parameters()
            + self.v_proj.lora_parameters()
        )


class FeedForwardNetwork(nn.Module):
    """
    Transformer 前馈网络。

    FFN:
        Linear -> GELU -> Dropout -> Linear

    第一版保持 FFN 参数冻结。
    """

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.0,
        ffn_hidden_dim: int | None = None
    ):

        super().__init__()

        intermediate_dim = (
            ffn_hidden_dim
            if ffn_hidden_dim is not None
            else hidden_dim * 4
        )

        self.network = nn.Sequential(

            nn.Linear(
                hidden_dim,
                intermediate_dim
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                intermediate_dim,
                hidden_dim
            ),

            nn.Dropout(dropout)
        )

        self.network.requires_grad_(False)

    def forward(self, x):

        return self.network(x)


class TransformerBlock(nn.Module):
    """
    Pre-LN Transformer Encoder Block。

    结构：

        X
        |
        LayerNorm
        |
        Attention
        |
        Residual
        |
        LayerNorm
        |
        FFN
        |
        Residual
        |
        Output

    只有 Q/V 位置的 LoRA 参数可训练。
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
        dropout: float = 0.0,
        ffn_hidden_dim: int | None = None
    ):

        super().__init__()

        self.hidden_dim = hidden_dim

        # ----------------------------------
        # 1. Attention
        # ----------------------------------

        self.norm1 = nn.LayerNorm(
            hidden_dim
        )

        self.attention = MultiHeadSelfAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            dropout=dropout
        )

        # ----------------------------------
        # 2. Feed Forward
        # ----------------------------------

        self.norm2 = nn.LayerNorm(
            hidden_dim
        )

        self.ffn = FeedForwardNetwork(
            hidden_dim=hidden_dim,
            dropout=dropout,
            ffn_hidden_dim=ffn_hidden_dim
        )

        # ----------------------------------
        # 3. 冻结基础模型参数
        # ----------------------------------

        for parameter in self.parameters():

            parameter.requires_grad_(False)

        # ----------------------------------
        # 4. 重新启用 LoRA 参数
        # ----------------------------------

        for parameter in self.attention.lora_parameters():

            parameter.requires_grad_(True)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                "Transformer input must have shape [B, L, D]."
            )

        if x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden_dim={self.hidden_dim}, "
                f"got {x.shape[-1]}."
            )

        # Attention + Residual
        x = x + self.attention(
            self.norm1(x)
        )

        # FFN + Residual
        x = x + self.ffn(
            self.norm2(x)
        )

        return x

    def lora_parameters(self):
        """
        返回当前 Transformer Block 所有 LoRA 参数。
        """

        return self.attention.lora_parameters()