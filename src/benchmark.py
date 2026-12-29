"""Thesis experiment runner and report artifact generator."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from .evaluate import run_evaluation
from .train import run_training
from .utils import load_config


def _deep_update(target: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge updates into a configuration dictionary."""
    for key, value in updates.items():
        destination = target
        parts = key.split(".")
        for part in parts[:-1]:
            existing = destination.setdefault(part, {})
            if not isinstance(existing, dict):
                raise ValueError(f"Cannot override {key!r}: {part!r} is not a mapping.")
            destination = existing
        final_key = parts[-1]
        if isinstance(value, dict) and isinstance(destination.get(final_key), dict):
            _deep_update(destination[final_key], value)
        else:
            destination[final_key] = copy.deepcopy(value)
    return target


def _resolve_base_config(value: str | Path, suite_path: Path) -> Path:
    """Resolve a base config relative to the suite first, then the working directory."""
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    relative_to_suite = suite_path.parent / candidate
    return relative_to_suite if relative_to_suite.is_file() else candidate


def _experiment_config(
    base: dict[str, Any], experiment: dict[str, Any]
) -> dict[str, Any]:
    """Deep-copy a base config and apply one experiment's overrides."""
    config = copy.deepcopy(base)
    direct_keys = {"model", "dataset", "training", "seed", "device", "output_dir"}
    direct_overrides = {
        key: value
        for key, value in experiment.items()
        if key in direct_keys or key.split(".", 1)[0] in direct_keys
    }
    _deep_update(config, direct_overrides)
    if "overrides" in experiment:
        if not isinstance(experiment["overrides"], dict):
            raise ValueError("Each experiment overrides field must be a mapping.")
        _deep_update(config, experiment["overrides"])
    return config


def _run_directory_name(index: int, name: str) -> str:
    """Create a filesystem-safe, stable name for an experiment run directory."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return f"{index:02d}_{slug or 'experiment'}"


def _escape_markdown(value: Any) -> str:
    """Escape table separators in a Markdown cell."""
    return str(value).replace("|", "\\|")


def _format_markdown_table(records: list[dict[str, Any]]) -> str:
    """Format benchmark results as a report-ready Markdown table."""
    lines = [
        "| Experiment | Group | Model | Params | Size (MB) | Latency (ms) | "
        "Val Acc | Test Top-1 | Test Top-3 | Macro-F1 | Train Time (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_markdown(record["name"]),
                    _escape_markdown(record["group"]),
                    _escape_markdown(record["model_name"]),
                    f"{int(record['params']):,}",
                    f"{float(record['model_size_mb']):.2f}",
                    f"{float(record['latency_ms']):.3f}",
                    f"{float(record['best_val_acc']):.2%}",
                    f"{float(record['test_top1']):.2%}",
                    f"{float(record['test_top3']):.2%}",
                    f"{float(record['macro_f1']):.4f}",
                    f"{float(record['train_time_sec']):.2f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _escape_latex(value: Any) -> str:
    """Escape user-provided text for safe use inside a LaTeX table."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def _format_latex_table(records: list[dict[str, Any]]) -> str:
    """Format benchmark results as a booktabs LaTeX table."""
    lines = [
        r"\begin{table*}[htbp]",
        r"  \centering",
        r"  \caption{Model comparison and augmentation ablation results.}",
        r"  \label{tab:thesis-experiments}",
        r"  \scriptsize",
        r"  \begin{tabular}{lllrrrrrrrr}",
        r"    \toprule",
        r"    Experiment & Group & Model & Params & Size & Latency & Val & "
        r"Top-1 & Top-3 & F1 & Time \\",
        r"    & & & (M) & (MB) & (ms) & (\%) & (\%) & (\%) & & (s) \\",
        r"    \midrule",
    ]
    for record in records:
        cells = [
            _escape_latex(record["name"]),
            _escape_latex(record["group"]),
            _escape_latex(record["model_name"]),
            f"{int(record['params']) / 1_000_000:.2f}",
            f"{float(record['model_size_mb']):.2f}",
            f"{float(record['latency_ms']):.3f}",
            f"{100.0 * float(record['best_val_acc']):.2f}",
            f"{100.0 * float(record['test_top1']):.2f}",
            f"{100.0 * float(record['test_top3']):.2f}",
            f"{float(record['macro_f1']):.4f}",
            f"{float(record['train_time_sec']):.2f}",
        ]
        lines.append("    " + " & ".join(cells) + r" \\")
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _annotate_points(axis: Axes, records: list[dict[str, Any]], x_key: str) -> None:
    """Label scatter points with concise experiment names."""
    for record in records:
        x_value = float(record[x_key])
        if x_key == "params":
            x_value /= 1_000_000
        axis.annotate(
            str(record["name"]),
            (x_value, 100.0 * float(record["test_top1"])),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )


def _plot_comparison(
    records: list[dict[str, Any]], output_path: Path
) -> None:
    """Create a 300-DPI efficiency comparison and validation-curve figure."""
    groups = list(dict.fromkeys(str(record["group"]) for record in records))
    colors = plt.get_cmap("tab10")
    group_colors = {group: colors(index % 10) for index, group in enumerate(groups)}
    markers = ["o", "s", "^", "D", "v", "P", "X"]

    figure = plt.figure(figsize=(13, 8))
    grid = figure.add_gridspec(2, 2, width_ratios=[1.0, 1.45], hspace=0.38, wspace=0.3)
    latency_axis = figure.add_subplot(grid[0, 0])
    parameter_axis = figure.add_subplot(grid[1, 0])
    curve_axis = figure.add_subplot(grid[:, 1])

    for group_index, group in enumerate(groups):
        group_records = [record for record in records if record["group"] == group]
        kwargs = {
            "label": group,
            "color": group_colors[group],
            "marker": markers[group_index % len(markers)],
            "s": 55,
            "alpha": 0.9,
        }
        latency_axis.scatter(
            [float(record["latency_ms"]) for record in group_records],
            [100.0 * float(record["test_top1"]) for record in group_records],
            **kwargs,
        )
        parameter_axis.scatter(
            [int(record["params"]) / 1_000_000 for record in group_records],
            [100.0 * float(record["test_top1"]) for record in group_records],
            **kwargs,
        )

    _annotate_points(latency_axis, records, "latency_ms")
    _annotate_points(parameter_axis, records, "params")
    latency_axis.set(
        title="Test accuracy vs. inference latency",
        xlabel="Latency (ms/image)",
        ylabel="Top-1 accuracy (%)",
    )
    parameter_axis.set(
        title="Test accuracy vs. parameter count",
        xlabel="Parameters (millions)",
        ylabel="Top-1 accuracy (%)",
    )

    line_styles = ["-", "--", "-.", ":"]
    group_positions: dict[str, int] = {}
    for record in records:
        group = str(record["group"])
        group_position = group_positions.get(group, 0)
        group_positions[group] = group_position + 1
        history_path = Path(record["run_dir"]) / "history.csv"
        if not history_path.is_file():
            continue
        with history_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        curve_axis.plot(
            [int(row["epoch"]) for row in rows],
            [100.0 * float(row["val_acc"]) for row in rows],
            label=str(record["name"]),
            color=group_colors[group],
            linestyle=line_styles[group_position % len(line_styles)],
            marker="o",
            markersize=4,
            linewidth=1.7,
        )
    curve_axis.set(
        title="Validation accuracy by epoch",
        xlabel="Epoch",
        ylabel="Validation accuracy (%)",
    )
    curve_axis.legend(fontsize=8, frameon=True)

    for axis in (latency_axis, parameter_axis, curve_axis):
        axis.grid(alpha=0.22, linestyle="--")
        axis.spines[["top", "right"]].set_visible(False)
    latency_axis.legend(frameon=True, fontsize=8)
    parameter_axis.legend(frameon=True, fontsize=8)
    figure.suptitle("Thesis experiment comparison", fontsize=16, fontweight="bold")
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def run_benchmark(
    suite_path: str | Path,
    *,
    epochs: int | None = None,
    max_train_batches: int | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run every suite experiment and generate JSON, tables, and a comparison chart."""
    suite_file = Path(suite_path)
    suite = load_config(suite_file)
    experiments = suite.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("The suite must define a non-empty experiments list.")
    if "base_config" not in suite:
        raise ValueError("The suite must define base_config.")

    base_path = _resolve_base_config(str(suite["base_config"]), suite_file)
    base_config = load_config(base_path)
    destination = Path(
        output_dir
        if output_dir is not None
        else suite.get("output_dir", "outputs/thesis_benchmark")
    )
    destination.mkdir(parents=True, exist_ok=True)
    runs_directory = destination / "runs"
    runs_directory.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for index, experiment in enumerate(experiments, start=1):
        if not isinstance(experiment, dict) or "name" not in experiment:
            raise ValueError("Every experiment must be a mapping with a name.")
        name = str(experiment["name"])
        group = str(experiment.get("group", "default"))
        config = _experiment_config(base_config, experiment)
        if epochs is not None:
            config.setdefault("training", {})["epochs"] = epochs
        run_dir = runs_directory / _run_directory_name(index, name)
        config["output_dir"] = str(run_dir)
        training_summary = run_training(
            config, max_train_batches=max_train_batches, verbose=False
        )
        evaluation_summary = run_evaluation(
            training_summary["best_checkpoint"],
            output_dir=run_dir / "evaluation",
            device=str(config.get("device", "auto")),
        )
        records.append(
            {
                "name": name,
                "group": group,
                "model_name": training_summary["model_name"],
                "params": training_summary["params"],
                "model_size_mb": training_summary["model_size_mb"],
                "latency_ms": training_summary["latency_ms"],
                "best_val_acc": training_summary["best_val_acc"],
                "test_top1": evaluation_summary["top1_accuracy"],
                "test_top3": evaluation_summary["top3_accuracy"],
                "macro_f1": evaluation_summary["macro_f1"],
                "train_time_sec": training_summary["train_time_sec"],
                "run_dir": str(run_dir),
            }
        )

    summary_path = destination / "benchmark_summary.json"
    markdown_path = destination / "comparison_table.md"
    latex_path = destination / "comparison_table.tex"
    chart_path = destination / "model_comparison.png"
    result: dict[str, Any] = {
        "suite": str(suite_file),
        "output_dir": str(destination),
        "experiments": records,
        "artifacts": {
            "summary": str(summary_path),
            "markdown_table": str(markdown_path),
            "latex_table": str(latex_path),
            "chart": str(chart_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    markdown_path.write_text(_format_markdown_table(records), encoding="utf-8")
    latex_path.write_text(_format_latex_table(records), encoding="utf-8")
    _plot_comparison(records, chart_path)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a thesis benchmark suite.")
    parser.add_argument("--suite", required=True, help="Path to the suite YAML file.")
    parser.add_argument("--epochs", type=int, help="Override epochs for every experiment.")
    parser.add_argument(
        "--max-train-batches",
        type=int,
        help="Limit training batches per epoch for quick smoke runs.",
    )
    parser.add_argument("--output-dir", help="Benchmark artifact directory.")
    return parser.parse_args()


def main() -> None:
    """Run the benchmark suite from command-line arguments."""
    args = _parse_args()
    result = run_benchmark(
        args.suite,
        epochs=args.epochs,
        max_train_batches=args.max_train_batches,
        output_dir=args.output_dir,
    )
    print(f"Completed {len(result['experiments'])} experiments.")
    print(f"Summary: {result['artifacts']['summary']}")


if __name__ == "__main__":
    main()
