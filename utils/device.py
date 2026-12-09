import warnings
from contextlib import nullcontext

import torch


def resolve_device(config) -> torch.device:
    """
    根据实验配置确定运行设备。

    支持：
        cpu
        cuda
        auto
    """

    runtime = config["runtime"]

    requested_device = runtime["device"]
    allow_fallback = runtime["allow_fallback"]

    # --------------------------------------
    # 1. 明确使用 CPU
    # --------------------------------------

    if requested_device == "cpu":
        return torch.device("cpu")

    # --------------------------------------
    # 2. 自动选择设备
    # --------------------------------------

    if requested_device == "auto":

        if torch.cuda.is_available():
            return torch.device("cuda")

        return torch.device("cpu")

    # --------------------------------------
    # 3. 明确使用 GPU
    # --------------------------------------

    if requested_device == "cuda":

        if torch.cuda.is_available():
            return torch.device("cuda")

        if allow_fallback:

            warnings.warn(
                "CUDA is unavailable. "
                "Falling back to CPU.",
                RuntimeWarning
            )

            return torch.device("cpu")

        raise RuntimeError(
            "CUDA was requested, but CUDA is unavailable. "
            "Please check your PyTorch installation "
            "and GPU environment."
        )

    raise ValueError(
        f"Unsupported device: {requested_device}"
    )


def autocast_context(
    config,
    device: torch.device
):
    """
    创建混合精度上下文。

    CPU Debug 默认不启用混合精度。
    CUDA 训练可以使用 FP16 或 BF16。
    """

    runtime = config["runtime"]

    if not runtime["mixed_precision"]:
        return nullcontext()

    if device.type != "cuda":

        warnings.warn(
            "Mixed precision is enabled, "
            "but the selected device is not CUDA. "
            "Autocast will be disabled.",
            RuntimeWarning
        )

        return nullcontext()

    precision = runtime["precision"]

    if precision == "fp16":
        dtype = torch.float16

    elif precision == "bf16":

        supported = (
            hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        )

        if not supported:
            raise RuntimeError(
                "The selected GPU does not support BF16."
            )

        dtype = torch.bfloat16

    else:
        raise ValueError(
            f"Unsupported precision: {precision}"
        )

    return torch.autocast(
        device_type="cuda",
        dtype=dtype
    )