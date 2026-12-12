import torch.nn as nn
import copy

from models.client import ClientModel
from models.server import ServerModel
from models.transformer_block import TransformerBlock


def build_split_models(config):
    """
    根据配置创建 Split Learning 的客户端和服务器模型。

    客户端：
        Input Projection
        + split_layer 个 Transformer Block

    服务器：
        num_layers - split_layer 个 Transformer Block
        + Classification Head

    注意：
        每个 TransformerBlock 都是独立实例，
        不共享 LoRA 参数。
    """

    # =====================================
    # 1. 读取模型配置
    # =====================================

    model_config = config["model"]
    lora_config = config["lora"]
    data_config = config["data"]

    hidden_dim = model_config["hidden_dim"]
    num_heads = model_config["num_heads"]

    num_layers = model_config["num_layers"]
    split_layer = model_config["split_layer"]

    dropout = model_config["dropout"]

    # None 表示使用 hidden_dim * 4
    ffn_hidden_dim = model_config.get("ffn_hidden_dim")

    lora_rank = lora_config["rank"]
    lora_alpha = lora_config["alpha"]
    lora_dropout = lora_config["dropout"]

    input_dim = data_config["input_dim"]
    sequence_length = data_config["sequence_length"]
    num_classes = data_config["num_classes"]

    use_positional_embedding = model_config.get(
        "use_positional_embedding",
        True,
    )

    # =====================================
    # 2. 检查切分配置
    # =====================================

    if not 1 <= split_layer < num_layers:
        raise ValueError(
            f"split_layer must satisfy "
            f"1 <= split_layer < num_layers, "
            f"but got split_layer={split_layer}, "
            f"num_layers={num_layers}"
        )

    # =====================================
    # 3. 创建客户端 Transformer Blocks
    # =====================================

    client_blocks = []

    for _ in range(split_layer):

        block = TransformerBlock(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            dropout=dropout,
            ffn_hidden_dim=ffn_hidden_dim,
        )

        client_blocks.append(block)

    # Sequential 将多个 Block 按顺序连接
    client_transformer = nn.Sequential(
        *client_blocks
    )

    # =====================================
    # 4. 创建服务器 Transformer Blocks
    # =====================================

    server_blocks = []

    server_layer_count = num_layers - split_layer

    for _ in range(server_layer_count):

        block = TransformerBlock(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            dropout=dropout,
            ffn_hidden_dim=ffn_hidden_dim,
        )

        server_blocks.append(block)

    server_transformer = nn.Sequential(
        *server_blocks
    )

    # =====================================
    # 5. 组装客户端模型
    # =====================================

    client = ClientModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        transformer_block=client_transformer,
        sequence_length=sequence_length,
        use_positional_embedding=use_positional_embedding,
    )

    # =====================================
    # 6. 组装服务器模型
    # =====================================

    server = ServerModel(
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        transformer_block=server_transformer,
    )

    return client, server

def build_federated_models(config):
    """
    创建多客户端模型和一个共享服务器模型。

    所有客户端：
        1. 初始参数完全相同。
        2. 参数存储相互独立。
        3. 后续可以独立训练。

    服务器：
        只有一个实例，由所有客户端共享。

    Returns:
        clients: 客户端模型列表
        server: 共享服务器模型
    """

    num_clients = config["data"]["num_clients"]

    if num_clients < 1:
        raise ValueError(
            f"num_clients must be >= 1, got {num_clients}"
        )

    # 创建一套初始客户端模型和服务器模型
    base_client, server = build_split_models(config)

    # 深拷贝生成独立客户端
    clients = [
        copy.deepcopy(base_client)
        for _ in range(num_clients)
    ]

    return clients, server