import pytest
import torch

from utils.config import load_config
from utils.device import (
    resolve_device,
    autocast_context
)


def test_cpu_device():

    config = load_config(
        "configs/test_cpu.yaml"
    )

    device = resolve_device(config)

    assert device.type == "cpu"


def test_cpu_autocast_context():

    config = load_config(
        "configs/test_cpu.yaml"
    )

    device = resolve_device(config)

    with autocast_context(config, device):

        x = torch.ones(2, 2)

        y = x * 2

    assert torch.equal(
        y,
        torch.full((2, 2), 2.0)
    )


def test_cuda_device_selection():

    config = load_config(
        "configs/cifar10_gpu.yaml"
    )

    if torch.cuda.is_available():

        device = resolve_device(config)

        assert device.type == "cuda"

    else:

        with pytest.raises(RuntimeError):

            resolve_device(config)