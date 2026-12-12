from pathlib import Path

import torch

from utils.config import load_config
from models.factory import build_federated_models


def test_build_federated_models():

    torch.manual_seed(123)

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

    # 创建多个客户端和一个共享服务器
    clients, server = build_federated_models(config)

    num_clients = config["data"]["num_clients"]

    # 1. 检查客户端数量
    assert len(clients) == num_clients

    # 2. 检查客户端不是同一个模型对象
    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            assert clients[i] is not clients[j]

    # 3. 检查客户端初始参数完全相同
    for client in clients[1:]:
        for p0, p1 in zip(
            clients[0].parameters(),
            client.parameters()
        ):
            assert torch.equal(p0, p1)

    # 4. 检查不同客户端没有共享参数存储
    for i in range(num_clients):
        ptrs_i = {
            p.data_ptr()
            for p in clients[i].parameters()
        }

        for j in range(i + 1, num_clients):
            ptrs_j = {
                p.data_ptr()
                for p in clients[j].parameters()
            }

            assert ptrs_i.isdisjoint(ptrs_j)

    # 5. 修改客户端 0 的参数，检查其他客户端不受影响
    if num_clients >= 2:

        client1_before = [
            p.detach().clone()
            for p in clients[1].parameters()
        ]

        with torch.no_grad():
            parameter = next(clients[0].parameters())
            parameter.add_(1.0)

        for p, old in zip(
            clients[1].parameters(),
            client1_before
        ):
            assert torch.equal(p, old)


def test_federated_server_is_separate_from_clients():

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

    clients, server = build_federated_models(config)

    server_ptrs = {
        p.data_ptr()
        for p in server.parameters()
    }

    for client in clients:

        client_ptrs = {
            p.data_ptr()
            for p in client.parameters()
        }

        assert server_ptrs.isdisjoint(client_ptrs)
        