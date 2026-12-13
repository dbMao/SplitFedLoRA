import csv
import json
from pathlib import Path

import torch


CSV_FIELDS = [
    "round",
    "aggregated",
    "client_id",
    "client_examples",
    "client_steps",
    "client_loss",

    "start_mean_norm",
    "start_total_variance",
    "start_gradient_norm",

    "pre_mean_norm",
    "pre_total_variance",
    "pre_gradient_norm",

    "post_mean_norm",
    "post_total_variance",
    "post_gradient_norm",

    "local_mean_shift",
    "local_covariance_shift",
    "local_gradient_shift",
    "local_gradient_direction_similarity",

    "local_mixture_mean_shift",
    "local_mixture_variance_shift",
    "local_mixture_covariance_shift",
    "local_mixture_mean_relative_shift",
    "local_mixture_covariance_relative_shift",

    "aggregation_mean_shift",
    "aggregation_covariance_shift",
    "aggregation_gradient_shift",
    "aggregation_gradient_direction_similarity",

    "aggregation_mixture_mean_shift",
    "aggregation_mixture_variance_shift",
    "aggregation_mixture_covariance_shift",
    "aggregation_mixture_mean_relative_shift",
    "aggregation_mixture_covariance_relative_shift",
]


def to_jsonable(value):
    """
    将 Tensor、字典和列表转换为 JSON 可序列化对象。
    """

    if isinstance(value, torch.Tensor):

        return value.detach().cpu().tolist()

    if isinstance(value, dict):

        return {
            str(key): to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            to_jsonable(item)
            for item in value
        ]

    if isinstance(value, (int, float, str, bool)):

        return value

    if value is None:
        return None

    raise TypeError(
        f"Unsupported JSON type: {type(value)}"
    )


def get_client_value(section, key, client_id):
    """
    获取某个诊断指标中指定客户端的数值。
    """

    if section is None:
        return None

    value = section.get(key)

    if value is None:
        return None

    if isinstance(value, torch.Tensor):

        if value.ndim == 0:
            return value.item()

        return value[client_id].item()

    if isinstance(value, (list, tuple)):

        item = value[client_id]

        if isinstance(item, torch.Tensor):

            if item.numel() == 1:
                return item.item()

        return item

    return value


def compact_phase_snapshot(snapshot):
    """
    生成适合长期保存的诊断摘要。

    默认不保存完整梯度向量和完整协方差矩阵，
    避免 GPU 实验产生过大的 JSON 文件。
    """

    if snapshot is None:
        return None

    representation = snapshot["representation"]
    gradient = snapshot["gradient"]

    return {
        "representation": {
            "means": representation["means"],
            "variances": representation["variances"],
            "mean_norm": representation["mean_norm"],
            "total_variance": representation["total_variance"],
            "num_examples": representation["num_examples"],
            "num_tokens": representation["num_tokens"],

            "mean_l2_distance": representation[
                "mean_l2_distance"
            ],

            "covariance_frobenius_distance": representation[
                "covariance_frobenius_distance"
            ],
        },

        "gradient": {
            "gradient_norms": gradient["gradient_norms"],

            "cosine_similarity": gradient[
                "cosine_similarity"
            ],

            "num_examples": gradient["num_examples"],

            "gradient_consistency_error": gradient[
                "gradient_consistency_error"
            ],

            "num_lora_parameter_tensors": gradient[
                "num_lora_parameter_tensors"
            ],

            "num_lora_parameter_elements": gradient[
                "num_lora_parameter_elements"
            ],
        },
    }


def compact_diagnostics(diagnostics):
    """
    整理完整诊断字典，准备写入 JSON。
    """

    if diagnostics is None:
        return None

    result = {}

    for phase in (
        "round_start",
        "pre_aggregation",
        "post_aggregation",
    ):

        if phase in diagnostics:

            result[phase] = compact_phase_snapshot(
                diagnostics[phase]
            )

    for phase in (
        "local_training_change",
        "aggregation_change",
    ):

        if phase in diagnostics:

            result[phase] = diagnostics[phase]

    if "aggregated" in diagnostics:

        result["aggregated"] = diagnostics["aggregated"]

    return to_jsonable(result)


class ExperimentLogger:
    """
    SplitFedLoRA 实验日志管理器。

    输出：

        metrics.csv
        diagnostics.jsonl
        raw/

    CSV：
        每个 Round、每个客户端一行。

    JSONL：
        每个 Round 一行，保存完整的诊断摘要。

    raw：
        可选保存原始诊断 Tensor。
    """

    def __init__(
        self,
        output_dir,
        save_raw_diagnostics=False,
    ):

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.csv_path = (
            self.output_dir / "metrics.csv"
        )

        self.jsonl_path = (
            self.output_dir / "diagnostics.jsonl"
        )

        self.raw_dir = (
            self.output_dir / "raw"
        )

        self.save_raw_diagnostics = (
            save_raw_diagnostics
        )

        if self.save_raw_diagnostics:

            self.raw_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

    def _build_csv_rows(
        self,
        round_index,
        result,
    ):

        training = result.get("training")
        diagnostics = result.get("diagnostics")

        if diagnostics is None:
            diagnostics = {}

        # 判断客户端数量
        if training is not None:

            num_clients = len(
                training["client_losses"]
            )

        elif "round_start" in diagnostics:

            num_clients = len(
                diagnostics["round_start"]["representation"]["num_examples"]
            )

        else:

            raise ValueError(
                "Unable to determine number of clients."
            )

        rows = []

        start = diagnostics.get("round_start")
        pre = diagnostics.get("pre_aggregation")
        post = diagnostics.get("post_aggregation")

        local_change = diagnostics.get(
            "local_training_change"
        )

        aggregation_change = diagnostics.get(
            "aggregation_change"
        )

        aggregated = result.get("aggregated")

        if aggregated is None:

            aggregated = diagnostics.get(
                "aggregated",
                True,
            )

        for client_id in range(num_clients):

            row = {
                "round": round_index,
                "aggregated": int(bool(aggregated)),
                "client_id": client_id,
            }

            # -----------------------------
            # 训练统计
            # -----------------------------

            if training is not None:

                row["client_examples"] = (
                    training["client_examples"][client_id]
                )

                row["client_steps"] = (
                    training["client_steps"][client_id]
                )

                row["client_loss"] = (
                    training["client_losses"][client_id]
                )

            # -----------------------------
            # Round Start
            # -----------------------------

            if start is not None:

                rep = start["representation"]
                grad = start["gradient"]

                row["start_mean_norm"] = (
                    get_client_value(
                        rep,
                        "mean_norm",
                        client_id,
                    )
                )

                row["start_total_variance"] = (
                    get_client_value(
                        rep,
                        "total_variance",
                        client_id,
                    )
                )

                row["start_gradient_norm"] = (
                    get_client_value(
                        grad,
                        "gradient_norms",
                        client_id,
                    )
                )

            # -----------------------------
            # Pre-Aggregation
            # -----------------------------

            if pre is not None:

                rep = pre["representation"]
                grad = pre["gradient"]

                row["pre_mean_norm"] = (
                    get_client_value(
                        rep,
                        "mean_norm",
                        client_id,
                    )
                )

                row["pre_total_variance"] = (
                    get_client_value(
                        rep,
                        "total_variance",
                        client_id,
                    )
                )

                row["pre_gradient_norm"] = (
                    get_client_value(
                        grad,
                        "gradient_norms",
                        client_id,
                    )
                )

            # -----------------------------
            # Post-Aggregation
            # -----------------------------

            if post is not None:

                rep = post["representation"]
                grad = post["gradient"]

                row["post_mean_norm"] = (
                    get_client_value(
                        rep,
                        "mean_norm",
                        client_id,
                    )
                )

                row["post_total_variance"] = (
                    get_client_value(
                        rep,
                        "total_variance",
                        client_id,
                    )
                )

                row["post_gradient_norm"] = (
                    get_client_value(
                        grad,
                        "gradient_norms",
                        client_id,
                    )
                )

            # -----------------------------
            # Local Training Change
            # -----------------------------

            if local_change is not None:

                for name in (
                    "mean_shift",
                    "covariance_shift",
                    "gradient_shift",
                    "gradient_direction_similarity",
                ):

                    csv_name = (
                        "local_" + name
                    )

                    row[csv_name] = (
                        get_client_value(
                            local_change,
                            name,
                            client_id,
                        )
                    )

            # -----------------------------
            # Aggregation Change
            # -----------------------------

            if aggregation_change is not None:

                mapping = {
                    "mean_shift": "aggregation_mean_shift",
                    "covariance_shift": "aggregation_covariance_shift",
                    "gradient_shift": "aggregation_gradient_shift",

                    "gradient_direction_similarity": (
                        "aggregation_gradient_direction_similarity"
                    ),
                }

                for source_name, target_name in mapping.items():

                    row[target_name] = (
                        get_client_value(
                            aggregation_change,
                            source_name,
                            client_id,
                        )
                    )

            # -----------------------------
            # Mixture-distribution Changes
            # -----------------------------

            for prefix, change in (
                ("local", local_change),
                ("aggregation", aggregation_change),
            ):

                if change is None:
                    continue

                for name in (
                    "mixture_mean_shift",
                    "mixture_variance_shift",
                    "mixture_covariance_shift",
                    "mixture_mean_relative_shift",
                    "mixture_covariance_relative_shift",
                ):

                    row[f"{prefix}_{name}"] = (
                        change.get(name)
                    )

            rows.append(row)

        return rows

    def log_round(
        self,
        round_index,
        result,
    ):
        """
        持久化一个 Round 的结果。
        """

        # =====================================
        # 1. 写入 CSV
        # =====================================

        rows = self._build_csv_rows(
            round_index,
            result,
        )

        write_header = (
            not self.csv_path.exists()
            or self.csv_path.stat().st_size == 0
        )

        with self.csv_path.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDS,
                extrasaction="ignore",
            )

            if write_header:
                writer.writeheader()

            writer.writerows(rows)

            file.flush()

        # =====================================
        # 2. 整理 JSONL 内容
        # =====================================

        record = {
            "round": round_index,

            "aggregated": result.get("aggregated"),

            "completed": result.get("completed"),

            "stopped_at": result.get("stopped_at"),

            "training": result.get("training"),

            "aggregation": result.get("aggregation"),

            "trajectory": result.get("trajectory"),

            "evaluation": result.get("evaluation"),

            "diagnostics": compact_diagnostics(
                result.get("diagnostics")
            ),
        }

        record = to_jsonable(record)

        # =====================================
        # 3. 追加 JSONL
        # =====================================

        with self.jsonl_path.open(
            "a",
            encoding="utf-8",
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )

            file.write("\n")

            file.flush()

        # =====================================
        # 4. 可选保存原始诊断 Tensor
        # =====================================

        if self.save_raw_diagnostics:

            diagnostics = result.get("diagnostics")

            if diagnostics is not None:

                raw_path = (
                    self.raw_dir
                    / f"round_{round_index:04d}.pt"
                )

                torch.save(
                    diagnostics,
                    raw_path,
                )

        return {
            "csv_path": str(self.csv_path),
            "jsonl_path": str(self.jsonl_path),
        }