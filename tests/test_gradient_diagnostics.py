from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from utils.config import load_config
from models.factory import build_federated_models

from diagnostics.gradient import (
    probe_server_lora_gradients,
)


def clone_parameters(model):

    return [
        p.detach().clone()
        for p in model.parameters()
    ]


def test_server_lora_gradient_probe():

    torch.manual_seed(123)

    # =====================================
    # 1. 加载配置
    # =====================================

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_debug.yaml"
    )

    config["data"]["num_clients"] = 2

    input_dim = config["data"]["input_dim"]
    sequence_length = config["data"]["sequence_length"]
    num_classes = config["data"]["num_classes"]

    # =====================================
    # 2. 创建客户端和共享服务器
    # =====================================

    clients, server = build_federated_models(config)

    # =====================================
    # 3. 创建不同规模的 Probe Dataset
    # =====================================

    probe_loaders = []

    sample_counts = [8, 12]

    for client_id, count in enumerate(sample_counts):

        x = torch.randn(
            count,
            sequence_length,
            input_dim,
        )

        x = x + client_id * 1.0

        labels = (
            torch.arange(count) % num_classes
        )

        dataset = TensorDataset(x, labels)

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
        )

        probe_loaders.append(loader)

    # =====================================
    # 4. 保存模型参数
    # =====================================

    clients_before = [
        clone_parameters(client)
        for client in clients
    ]

    server_before = clone_parameters(server)

    # =====================================
    # 5. 记录服务器前向传播 Batch Size
    # =====================================

    server_batch_sizes = []

    hook = server.register_forward_pre_hook(
        lambda module, inputs: server_batch_sizes.append(
            inputs[0].shape[0]
        )
    )

    # =====================================
    # 6. 执行梯度探测
    # =====================================

    result = probe_server_lora_gradients(
        clients=clients,
        server=server,
        probe_loaders=probe_loaders,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
    )

    hook.remove()

    # =====================================
    # 7. 检查服务器确实接收拼接批次
    # =====================================

    assert server_batch_sizes == [8, 8, 4]

    # =====================================
    # 8. 检查各客户端梯度
    # =====================================

    assert len(result["gradient_vectors"]) == 2

    g1, g2 = result["gradient_vectors"]

    assert g1.ndim == 1
    assert g2.ndim == 1

    assert g1.shape == g2.shape

    assert torch.isfinite(g1).all()
    assert torch.isfinite(g2).all()

    assert torch.all(
        result["gradient_norms"] > 1e-12
    )

    # =====================================
    # 9. 检查余弦相似度
    # =====================================

    similarity = result["cosine_similarity"]

    assert similarity.shape == (2, 2)

    assert torch.isfinite(similarity).all()

    assert torch.allclose(
        similarity,
        similarity.T,
        atol=1e-6,
    )

    assert torch.allclose(
        torch.diag(similarity),
        torch.ones(2),
        atol=1e-5,
    )

    # =====================================
    # 10. 检查联合梯度与加权梯度的一致性
    # =====================================

    assert result["num_examples"] == [8, 12]

    assert result["total_examples"] == 20

    assert result["gradient_consistency_error"] < 1e-5

    assert torch.allclose(
        result["global_gradient_vector"],
        result["weighted_client_gradient_vector"],
        atol=1e-5,
        rtol=1e-4,
    )

    # =====================================
    # 11. 检查探测没有修改参数
    # =====================================

    for client, old_parameters in zip(
        clients,
        clients_before,
    ):

        for parameter, old_value in zip(
            client.parameters(),
            old_parameters,
        ):

            assert torch.equal(
                parameter.detach(),
                old_value,
            )

    for parameter, old_value in zip(
        server.parameters(),
        server_before,
    ):

        assert torch.equal(
            parameter.detach(),
            old_value,
        )

    # =====================================
    # 12. 检查训练模式已恢复
    # =====================================

    assert all(
        client.training
        for client in clients
    )

    assert server.training


def test_gradient_probe_rejects_mismatched_loaders():

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_debug.yaml"
    )

    clients, server = build_federated_models(config)

    try:

        probe_server_lora_gradients(
            clients=clients,
            server=server,
            probe_loaders=[],
            criterion=nn.CrossEntropyLoss(),
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Expected ValueError for mismatched probe loaders."
        )