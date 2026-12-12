from pathlib import Path

import torch
import torch.nn as nn

from utils.config import load_config
from models.factory import build_split_models


def collect_lora_parameters(model):
    """
    收集模型中所有 TransformerBlock 的 LoRA 参数。
    """

    parameters = []

    for module in model.modules():

        if hasattr(module, "lora_parameters"):
            parameters.extend(
                module.lora_parameters()
            )

    return parameters


def test_build_split_models():

    # =====================================
    # 1. 加载 CPU 训练配置
    # =====================================

    project_root = Path(__file__).resolve().parents[1]

    config_path = (
        project_root / "configs" / "test_cpu.yaml"
    )

    config = load_config(config_path)

    # =====================================
    # 2. 创建双端模型
    # =====================================

    client, server = build_split_models(config)

    model_config = config["model"]

    assert client.position_embedding is not None

    assert client.position_embedding.shape == (
        1,
        config["data"]["sequence_length"],
        config["model"]["hidden_dim"],
    )

    expected_client_layers = model_config["split_layer"]

    expected_server_layers = (
        model_config["num_layers"]
        - model_config["split_layer"]
    )

    # =====================================
    # 3. 验证 Transformer Block 数量
    # =====================================

    assert isinstance(
        client.transformer_block,
        nn.Sequential,
    )

    assert isinstance(
        server.transformer_block,
        nn.Sequential,
    )

    assert len(client.transformer_block) == expected_client_layers

    assert len(server.transformer_block) == expected_server_layers

    # =====================================
    # 4. 验证两端 LoRA 参数
    # =====================================

    client_lora_params = collect_lora_parameters(client)

    server_lora_params = collect_lora_parameters(server)

    assert len(client_lora_params) > 0
    assert len(server_lora_params) > 0

    # 两端参数不能共享底层存储
    client_ptrs = {
        p.data_ptr() for p in client_lora_params
    }

    server_ptrs = {
        p.data_ptr() for p in server_lora_params
    }

    assert client_ptrs.isdisjoint(server_ptrs)

    # =====================================
    # 5. 验证两端前向传播
    # =====================================

    input_dim = config["data"]["input_dim"]
    sequence_length = config["data"]["sequence_length"]
    num_classes = config["data"]["num_classes"]
    hidden_dim = config["model"]["hidden_dim"]

    x = torch.randn(
        4,
        sequence_length,
        input_dim,
    )

    hidden_states = client(x)

    logits = server(hidden_states)

    assert hidden_states.shape == (
        4,
        sequence_length,
        hidden_dim,
    )

    assert logits.shape == (
        4,
        num_classes,
    )

    # =====================================
    # 6. 验证 LoRA 参数数量
    # =====================================

    assert all(
        p.requires_grad
        for p in client_lora_params
    )

    assert all(
        p.requires_grad
        for p in server_lora_params
    )