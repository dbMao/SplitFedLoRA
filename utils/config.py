from pathlib import Path
from typing import Any
import math
import yaml


class ConfigError(ValueError):
    """实验配置错误。"""
    pass


def _require_section(
    config: dict,
    name: str
) -> dict:

    value = config.get(name)

    if not isinstance(value, dict):
        raise ConfigError(
            f"Configuration section '{name}' "
            f"must be a dictionary."
        )

    return value


def _check_int(
    section: dict,
    key: str,
    minimum: int = 1
) -> int:

    value = section.get(key)

    if type(value) is not int or value < minimum:
        raise ConfigError(
            f"'{key}' must be an integer >= {minimum}, "
            f"got {value}."
        )

    return value


def _check_number(
    section: dict,
    key: str,
    minimum: float | None = None,
    maximum: float | None = None
) -> float:

    value = section.get(key)

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"'{key}' must be a number, got {value}."
        )

    value = float(value)

    if not math.isfinite(value):
        raise ConfigError(
            f"'{key}' must be finite."
        )

    if minimum is not None and value < minimum:
        raise ConfigError(
            f"'{key}' must be >= {minimum}."
        )

    if maximum is not None and value > maximum:
        raise ConfigError(
            f"'{key}' must be <= {maximum}."
        )

    return value


def _check_bool(
    section: dict,
    key: str
) -> bool:

    value = section.get(key)

    if not isinstance(value, bool):
        raise ConfigError(
            f"'{key}' must be a boolean."
        )

    return value


def validate_config(config: dict[str, Any]) -> None:
    """
    验证整个实验配置的合法性。

    如果配置存在问题，抛出 ConfigError。
    """

    if not isinstance(config, dict):
        raise ConfigError(
            "The root configuration must be a dictionary."
        )

    # --------------------------------------
    # 1. 检查必要配置区域
    # --------------------------------------

    experiment = _require_section(config, "experiment")
    runtime = _require_section(config, "runtime")
    data = _require_section(config, "data")
    model = _require_section(config, "model")
    lora = _require_section(config, "lora")
    training = _require_section(config, "training")
    aggregation = _require_section(config, "aggregation")
    diagnostics = _require_section(config, "diagnostics")
    output = _require_section(config, "output")

    # --------------------------------------
    # 2. Experiment
    # --------------------------------------

    if not isinstance(experiment.get("name"), str) or not experiment["name"]:
        raise ConfigError(
            "experiment.name must be a non-empty string."
        )

    _check_int(experiment, "seed", minimum=0)

    seeds = experiment.get("seeds")

    if seeds is not None:

        if (
            not isinstance(seeds, list)
            or not seeds
            or any(
                type(value) is not int
                or value < 0
                for value in seeds
            )
        ):
            raise ConfigError(
                "experiment.seeds must be a non-empty list "
                "of non-negative integers."
            )

    # --------------------------------------
    # 3. Runtime
    # --------------------------------------

    device = runtime.get("device")

    if device not in ("cpu", "cuda", "auto"):
        raise ConfigError(
            "runtime.device must be cpu, cuda or auto."
        )

    _check_bool(runtime, "allow_fallback")
    _check_bool(runtime, "mixed_precision")

    threads = runtime.get("threads")

    if threads is not None:

        if type(threads) is not int or threads < 1:
            raise ConfigError(
                "runtime.threads must be a positive integer."
            )

    if runtime.get("precision") not in ("fp16", "bf16"):
        raise ConfigError(
            "runtime.precision must be fp16 or bf16."
        )

    stop = _require_section(runtime, "stop")

    after_round = stop.get("after_round")
    after_phase = stop.get("after_phase")

    allowed_phases = {
        "round_start",
        "round_end",
        "post_aggregation"
    }

    if (after_round is None) != (after_phase is None):
        raise ConfigError(
            "after_round and after_phase must both be set "
            "or both be null."
        )

    if after_round is not None:

        if type(after_round) is not int or after_round < 1:
            raise ConfigError(
                "stop.after_round must be a positive integer."
            )

        if after_phase not in allowed_phases:
            raise ConfigError(
                f"Invalid stop.after_phase: {after_phase}."
            )

    # --------------------------------------
    # 4. Data
    # --------------------------------------

    _check_int(data, "num_clients", minimum=2)
    _check_int(data, "train_samples_per_client")
    _check_int(data, "probe_samples_per_client")

    dataset_name = data.get(
        "dataset",
        "synthetic",
    )

    if dataset_name not in (
        "synthetic",
        "cifar10",
        "cifar100",
    ):
        raise ConfigError(
            "data.dataset must be synthetic, "
            "cifar10 or cifar100."
        )

    _check_number(
        data,
        "heterogeneity",
        minimum=0.0,
        maximum=1.0
    )

    levels = data.get("heterogeneity_levels")

    if levels is not None:

        if (
            not isinstance(levels, list)
            or not levels
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= value <= 1.0
                for value in levels
            )
        ):
            raise ConfigError(
                "data.heterogeneity_levels must be a non-empty "
                "list of numbers in [0, 1]."
            )

    if dataset_name == "synthetic":

        _check_int(data, "input_dim")
        _check_int(data, "sequence_length")
        _check_int(data, "num_classes", minimum=2)

        _check_number(
            data,
            "noise_std",
            minimum=0.0
        )

        _check_number(
            data,
            "shift_scale",
            minimum=0.0
        )

    else:

        root = data.get("root")

        if not isinstance(root, str) or not root:
            raise ConfigError(
                "data.root must be a non-empty string "
                "for CIFAR datasets."
            )

        patch_size = _check_int(data, "patch_size")

        if 32 % patch_size != 0:
            raise ConfigError(
                "data.patch_size must divide 32."
            )

        input_dim = _check_int(data, "input_dim")

        sequence_length = _check_int(
            data,
            "sequence_length"
        )

        num_classes = _check_int(
            data,
            "num_classes",
            minimum=2
        )

        expected_input_dim = 3 * patch_size * patch_size

        expected_sequence_length = (
            32 // patch_size
        ) ** 2

        if input_dim != expected_input_dim:
            raise ConfigError(
                "data.input_dim must equal "
                f"3 * patch_size^2 = {expected_input_dim}."
            )

        if sequence_length != expected_sequence_length:
            raise ConfigError(
                "data.sequence_length must equal "
                f"(32 / patch_size)^2 = "
                f"{expected_sequence_length}."
            )

        expected_classes = (
            10 if dataset_name == "cifar10" else 100
        )

        if num_classes != expected_classes:
            raise ConfigError(
                f"{dataset_name} must use "
                f"num_classes={expected_classes}."
            )

        alpha_min = _check_number(
            data,
            "dirichlet_alpha_min",
            minimum=1e-12
        )

        alpha_max = _check_number(
            data,
            "dirichlet_alpha_max",
            minimum=1e-12
        )

        if alpha_min > alpha_max:
            raise ConfigError(
                "data.dirichlet_alpha_min must not "
                "exceed data.dirichlet_alpha_max."
            )

        if not isinstance(data.get("augment"), bool):
            raise ConfigError(
                "data.augment must be a boolean."
            )
    # --------------------------------------
    # 5. Model
    # --------------------------------------

    hidden_dim = _check_int(model, "hidden_dim")
    num_heads = _check_int(model, "num_heads")
    num_layers = _check_int(model, "num_layers")
    split_layer = _check_int(model, "split_layer")

    ffn_hidden_dim = model.get("ffn_hidden_dim")

    if ffn_hidden_dim is not None:

        if (
            type(ffn_hidden_dim) is not int
            or ffn_hidden_dim < 1
        ):
            raise ConfigError(
                "model.ffn_hidden_dim must be a positive integer."
            )

    if hidden_dim % num_heads != 0:
        raise ConfigError(
            "hidden_dim must be divisible by num_heads."
        )

    if split_layer >= num_layers:
        raise ConfigError(
            "split_layer must be smaller than num_layers. "
            "Both client and server must have at least one block."
        )

    _check_number(
        model,
        "dropout",
        minimum=0.0,
        maximum=1.0
    )

    use_positional_embedding = model.get(
        "use_positional_embedding"
    )

    if (
        use_positional_embedding is not None
        and not isinstance(
            use_positional_embedding,
            bool,
        )
    ):
        raise ConfigError(
            "model.use_positional_embedding must be "
            "a boolean."
        )

    # --------------------------------------
    # 6. LoRA
    # --------------------------------------

    rank = _check_int(lora, "rank")

    if rank > hidden_dim:
        raise ConfigError(
            "LoRA rank should not exceed hidden_dim "
            "in this experimental configuration."
        )

    _check_number(lora, "alpha", minimum=0.0)

    _check_number(
        lora,
        "dropout",
        minimum=0.0,
        maximum=1.0
    )

    # --------------------------------------
    # 7. Training
    # --------------------------------------

    rounds = _check_int(training, "rounds")

    _check_int(training, "local_epochs")
    _check_int(training, "batch_size")

    if training.get("max_batches_per_client") is not None:
        _check_int(training, "max_batches_per_client")

    patience = training.get("patience")

    if patience is not None:

        if type(patience) is not int or patience < 1:
            raise ConfigError(
                "training.patience must be a positive "
                "integer or null."
            )

    if training.get("min_delta") is not None:
        _check_number(
            training,
            "min_delta",
            minimum=0.0
        )

    if training.get("min_rounds") is not None:
        _check_int(training, "min_rounds")

    optimizer = training.get("optimizer")

    if optimizer not in ("sgd", "adam", "adamw"):
        raise ConfigError(
            "training.optimizer must be sgd, adam or adamw."
        )

    _check_number(
        training,
        "learning_rate",
        minimum=0.0
    )

    _check_number(
        training,
        "weight_decay",
        minimum=0.0
    )

    _check_number(
        training,
        "gradient_clip_norm",
        minimum=0.0
    )

    if optimizer in ("adam", "adamw"):

        betas = training.get("betas")

        if (
            not isinstance(betas, list)
            or len(betas) != 2
            or any(
                isinstance(b, bool)
                or not isinstance(b, (int, float))
                or not 0.0 <= b < 1.0
                for b in betas
            )
        ):
            raise ConfigError(
                "training.betas must contain two numbers in [0, 1)."
            )

    # --------------------------------------
    # 8. Aggregation
    # --------------------------------------

    if aggregation.get("method") != "fedavg":
        raise ConfigError(
            "Currently only fedavg is supported."
        )

    interval = _check_int(
        aggregation,
        "interval"
    )

    # --------------------------------------
    # 9. Stop condition
    # --------------------------------------

    if after_round is not None:

        if after_round > rounds:
            raise ConfigError(
                "stop.after_round cannot exceed training.rounds."
            )

        if (
            after_phase == "post_aggregation"
            and after_round % interval != 0
        ):
            raise ConfigError(
                "post_aggregation stop requires after_round "
                "to be divisible by aggregation.interval."
            )

    # --------------------------------------
    # 10. Diagnostics
    # --------------------------------------

    for key in (
        "enabled",
        "representation",
        "gradient",
        "optimizer_state",
        "adaptation"
    ):
        _check_bool(diagnostics, key)

    _check_int(diagnostics, "every_n_rounds")

    if diagnostics.get("probe_batch_size") is not None:
        _check_int(diagnostics, "probe_batch_size")

    if diagnostics.get("save_raw") is not None:
        _check_bool(diagnostics, "save_raw")

    _check_int(
        diagnostics,
        "max_probe_samples_per_client"
    )

    # --------------------------------------
    # 11. Output
    # --------------------------------------

    output_root = output.get("root")

    if (
        not isinstance(output_root, str)
        or not output_root
    ):
        raise ConfigError(
            "output.root must be a non-empty string."
        )

    _check_bool(output, "save_checkpoints")
    _check_int(output, "checkpoint_every_rounds")


def load_config(
    config_path: str | Path
) -> dict[str, Any]:
    """
    从 YAML 文件读取配置并进行合法性检查。

    Parameters
    ----------
    config_path:
        YAML 配置文件路径。

    Returns
    -------
    dict:
        实验配置字典。
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    try:
        with config_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            config = yaml.safe_load(file)

    except yaml.YAMLError as error:
        raise ConfigError(
            f"Failed to parse YAML: {error}"
        ) from error

    if config is None:
        raise ConfigError(
            "Configuration file is empty."
        )

    validate_config(config)

    return config