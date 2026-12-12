import argparse

from experiments.run_heterogeneity import main as run_training
from experiments.summarize_heterogeneity import summarize_study
from experiments.visualize_heterogeneity import visualize_heterogeneity


def main(argv=None):
    """
    依次执行：训练 -> 汇总 -> 绘图。

    --config / --output / --overwrite 会被主流程识别；
    其余参数原样透传给训练入口，例如：
        python main.py --rounds 10 --seeds 42 666 --alphas 0.0 0.5 1.0
    """

    parser = argparse.ArgumentParser(
        description=(
            "Run the full SplitFedLoRA pipeline: "
            "training, summarization and plotting."
        ),
        epilog=(
            "Other options are forwarded to the training step. "
            "Use 'python -m experiments.run_heterogeneity --help' "
            "to see all of them."
        ),
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="基础配置文件；默认由训练入口决定。",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出根目录；默认 output.root/heterogeneity_study。",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="输出目录非空时先删除再运行。",
    )

    args, extra_args = parser.parse_known_args(argv)

    train_args = []

    if args.config is not None:
        train_args.extend(["--config", args.config])

    if args.output is not None:
        train_args.extend(["--output", args.output])

    if args.overwrite:
        train_args.append("--overwrite")

    train_args.extend(extra_args)

    print("=" * 60)
    print("Step 1/3: training")
    print("=" * 60)

    output_root = run_training(train_args)

    print("=" * 60)
    print("Step 2/3: summarizing")
    print("=" * 60)

    summarize_study(output_root)

    print("=" * 60)
    print("Step 3/3: plotting")
    print("=" * 60)

    visualize_heterogeneity(output_root)

    print("=" * 60)
    print("Pipeline completed.")
    print(f"Output directory: {output_root}")
    print("=" * 60)

    return output_root


if __name__ == "__main__":
    main()
