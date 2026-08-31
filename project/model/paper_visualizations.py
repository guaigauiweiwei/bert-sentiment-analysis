# coding: UTF-8
"""
Paper-oriented visualizations for sentiment analysis experiments.

The script reads JSON result files from project/model/results and writes figures
to project/picture. It also provides helpers for later robustness and ablation
experiments stored as CSV files.

Examples:
    python project/model/paper_visualizations.py --fig fig4-1
    python project/model/paper_visualizations.py --fig all
    python project/model/paper_visualizations.py --fig line --csv project/model/results/robustness_weibo.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


# 仅保留最小引导推导,其余路径统一来自 common.paths
MODEL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_ROOT))

from common import paths  # noqa: E402

RESULTS_DIR = paths.RESULTS_DIR
PICTURE_DIR = paths.PICTURE_DIR
ROBUSTNESS_RESULT_FILE = paths.ROBUSTNESS_RESULTS_FILE
ABLATION_SUMMARY_FILE = paths.ABLATION_SUMMARY_JSON
DOMAIN_METRICS_FILE = paths.DOMAIN_METRICS_FILE

METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1"]
DATASETS = ["weibo", "chnsenticorp"]
MODELS = ["SVM", "CNN", "BiLSTM", "BERT", "ImprovedBert"]
FIG4_1_MODELS = ["SVM", "CNN", "BiLSTM", "ImprovedBert"]

DATASET_LABELS = {
    "weibo": "Weibo",
    "chnsenticorp": "ChnSentiCorp",
}

MODEL_LABELS = {
    "SVM": "SVM",
    "CNN": "CNN",
    "BiLSTM": "BiLSTM",
    "BERT": "BERT",
    "ImprovedBert": "ImprovedBert",
}

COLORS = {
    "SVM": "#4C78A8",
    "CNN": "#F58518",
    "BiLSTM": "#54A24B",
    "BERT": "#B279A2",
    "ImprovedBert": "#E45756",
    "weibo": "#4C78A8",
    "chnsenticorp": "#F58518",
}

ROBUSTNESS_SET_LABELS = {
    "weibo_original": "原始测试集",
    "weibo_no_emoji": "去表情符号",
    "weibo_normalized_punctuation": "重复标点归一化",
    "weibo_no_emotion_symbols": "去显性情绪符号",
    "weibo_weak_perturbation": "弱扰动",
}

ROBUSTNESS_ORDER = [
    "weibo_original",
    "weibo_no_emoji",
    "weibo_normalized_punctuation",
    "weibo_no_emotion_symbols",
    "weibo_weak_perturbation",
]

ROBUSTNESS_PERTURBATION_ORDER = [
    "weibo_no_emoji",
    "weibo_normalized_punctuation",
    "weibo_no_emotion_symbols",
    "weibo_weak_perturbation",
]

ABLATION_LABELS = {
    "01_baseline": "Baseline",
    "02_maxlen64": "MaxLen64",
    "03_mlp_head": "MLP Head",
    "04_mlp_dropout": "MLP+Dropout",
    "05_improved_full": "Improved Full",
}

DOMAIN_LABEL_ORDER = ["酒店住宿", "笔记本电脑", "书籍阅读"]


def get_font():
    candidates = [
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            return FontProperties(fname=str(font_path))
    return None


FONT = get_font()


def apply_style():
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#222222"
    plt.rcParams["grid.color"] = "#DDDDDD"
    plt.rcParams["grid.linewidth"] = 0.8
    plt.rcParams["savefig.dpi"] = 220


def set_text(ax, title, xlabel, ylabel):
    title_kwargs = {"fontsize": 14, "pad": 14}
    label_kwargs = {"fontsize": 11}
    if FONT:
        title_kwargs["fontproperties"] = FONT
        label_kwargs["fontproperties"] = FONT
    ax.set_title(title, **title_kwargs)
    ax.set_xlabel(xlabel, **label_kwargs)
    ax.set_ylabel(ylabel, **label_kwargs)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        if FONT:
            label.set_fontproperties(FONT)
        label.set_fontsize(10)


def save_figure(fig, filename):
    PICTURE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PICTURE_DIR / filename
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def load_result(model, dataset):
    result_file = RESULTS_DIR / f"{model}_{dataset}_result.json"
    if not result_file.exists():
        raise FileNotFoundError(f"Missing result file: {result_file}")
    with open(result_file, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload


def load_robustness_results():
    if not ROBUSTNESS_RESULT_FILE.exists():
        raise FileNotFoundError(f"Missing robustness result file: {ROBUSTNESS_RESULT_FILE}")
    with open(ROBUSTNESS_RESULT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_ablation_summary():
    if not ABLATION_SUMMARY_FILE.exists():
        raise FileNotFoundError(f"Missing ablation summary file: {ABLATION_SUMMARY_FILE}")
    with open(ABLATION_SUMMARY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_results(models=None, datasets=None):
    rows = []
    for dataset in datasets or DATASETS:
        for model in models or MODELS:
            result_file = RESULTS_DIR / f"{model}_{dataset}_result.json"
            if not result_file.exists():
                continue
            with open(result_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            metrics = payload.get("metrics", {})
            row = {
                "model": payload.get("model", model),
                "dataset": payload.get("dataset", dataset),
            }
            for metric in METRICS:
                row[metric] = float(metrics.get(metric, 0.0))
            rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No result JSON files found in {RESULTS_DIR}")
    return rows


def metric_value(rows, model, dataset, metric):
    for row in rows:
        if row["model"] == model and row["dataset"] == dataset:
            return row[metric]
    raise KeyError(f"No metric found: model={model}, dataset={dataset}, metric={metric}")


def plot_fig4_1():
    """Figure 4-1: F1 grouped bar chart for SVM/CNN/BiLSTM/ImprovedBert."""
    rows = collect_results(FIG4_1_MODELS, DATASETS)
    models = FIG4_1_MODELS
    x = list(range(len(models)))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for offset, dataset in [(-width / 2, "weibo"), (width / 2, "chnsenticorp")]:
        values = [metric_value(rows, model, dataset, "f1") for model in models]
        bars = ax.bar(
            [pos + offset for pos in x],
            values,
            width=width,
            label=DATASET_LABELS[dataset],
            color=COLORS[dataset],
        )
        ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=3, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[model] for model in models])
    ax.set_ylim(0.84, 1.01)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, "", "model", "F1 Score")
    legend_kwargs = {"frameon": False, "fontsize": 10}
    if FONT:
        legend_kwargs["prop"] = FONT
    ax.legend(**legend_kwargs)
    save_figure(fig, "fig4_1_model_f1_comparison.png")


def plot_metric_grouped(metric="f1", models=None, filename=None, title=None, xlabel="模型", ylabel=None):
    rows = collect_results(models or MODELS, DATASETS)
    models = models or MODELS
    x = list(range(len(models)))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for offset, dataset in [(-width / 2, "weibo"), (width / 2, "chnsenticorp")]:
        values = [metric_value(rows, model, dataset, metric) for model in models]
        bars = ax.bar(
            [pos + offset for pos in x],
            values,
            width=width,
            label=DATASET_LABELS[dataset],
            color=COLORS[dataset],
        )
        ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=3, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(model, model) for model in models], rotation=0)
    ax.set_ylim(0.84, 1.01)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, title if title is not None else f"两个数据集上各模型 {metric.upper()} 对比", xlabel, ylabel or metric.upper())
    legend_kwargs = {"frameon": False, "fontsize": 10}
    if FONT:
        legend_kwargs["prop"] = FONT
    ax.legend(**legend_kwargs)
    save_figure(fig, filename or f"grouped_{metric}_comparison.png")


def plot_bert_comparison(metric="f1", filename=None, title=None, xlabel="数据集", ylabel=None):
    rows = collect_results(["BERT", "ImprovedBert"], DATASETS)
    datasets = DATASETS
    x = list(range(len(datasets)))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    for offset, model in [(-width / 2, "BERT"), (width / 2, "ImprovedBert")]:
        values = [metric_value(rows, model, dataset, metric) for dataset in datasets]
        bars = ax.bar(
            [pos + offset for pos in x],
            values,
            width=width,
            label=MODEL_LABELS[model],
            color=COLORS[model],
        )
        ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=3, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[dataset] for dataset in datasets])
    ax.set_ylim(0.84, 1.01)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, title if title is not None else f"BERT 与 ImprovedBert {metric.upper()} 对比", xlabel, ylabel or metric.upper())
    legend_kwargs = {"frameon": False, "fontsize": 10}
    if FONT:
        legend_kwargs["prop"] = FONT
    ax.legend(**legend_kwargs)
    save_figure(fig, filename or f"bert_improvedbert_{metric}_comparison.png")


def plot_fig4_5_robustness_f1_line():
    payload = load_robustness_results()
    f1_summary = payload["f1_summary"]
    models = [model for model in MODELS if model in f1_summary["weibo_original"]]
    x_labels = [ROBUSTNESS_SET_LABELS[name] for name in ROBUSTNESS_ORDER]

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for model in models:
        values = [float(f1_summary[test_set][model]) for test_set in ROBUSTNESS_ORDER]
        ax.plot(
            x_labels,
            values,
            marker="o",
            linewidth=2.0,
            markersize=5,
            label=MODEL_LABELS.get(model, model),
            color=COLORS.get(model),
        )

    ax.set_ylim(0.60, 1.01)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, "", "测试集版本", "F1")
    for label in ax.get_xticklabels():
        label.set_rotation(15)
        label.set_ha("right")
    legend_kwargs = {"frameon": False, "fontsize": 10, "ncol": 3}
    if FONT:
        legend_kwargs["prop"] = FONT
    ax.legend(**legend_kwargs)
    save_figure(fig, "fig4_5_weibo_robustness_f1_line.png")


def plot_fig4_6_robustness_drop():
    payload = load_robustness_results()
    f1_summary = payload["f1_summary"]
    models = [model for model in MODELS if model in f1_summary["weibo_original"]]
    x = list(range(len(ROBUSTNESS_PERTURBATION_ORDER)))
    width = 0.15
    offsets = [(-2 * width), (-1 * width), 0, width, (2 * width)]

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for model, offset in zip(models, offsets):
        original = float(f1_summary["weibo_original"][model])
        drops = [
            original - float(f1_summary[test_set][model])
            for test_set in ROBUSTNESS_PERTURBATION_ORDER
        ]
        bars = ax.bar(
            [pos + offset for pos in x],
            drops,
            width=width,
            label=MODEL_LABELS.get(model, model),
            color=COLORS.get(model),
        )
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in drops], padding=3, fontsize=8, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([ROBUSTNESS_SET_LABELS[name] for name in ROBUSTNESS_PERTURBATION_ORDER])
    ax.set_ylim(0, 0.36)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, "", "扰动测试集", "F1下降幅度")
    for label in ax.get_xticklabels():
        label.set_rotation(15)
        label.set_ha("right")
    legend_kwargs = {"frameon": False, "fontsize": 10, "ncol": 3}
    if FONT:
        legend_kwargs["prop"] = FONT
    ax.legend(**legend_kwargs)
    save_figure(fig, "fig4_6_weibo_robustness_f1_drop.png")


def plot_fig4_8_ablation_f1():
    rows = load_ablation_summary()
    labels = [ABLATION_LABELS[row["variant_id"]] for row in rows]
    values = [float(row["f1"]) for row in rows]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars = ax.bar(labels, values, color="#4C78A8", width=0.6)
    ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=3, fontsize=9)
    ax.set_ylim(0.91, 0.955)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, "", "实验组", "F1")
    for label in ax.get_xticklabels():
        label.set_rotation(15)
        label.set_ha("right")
    save_figure(fig, "fig4_8_chnsenticorp_ablation_f1.png")


def plot_fig4_9_ablation_f1_gain():
    rows = load_ablation_summary()
    baseline_f1 = float(rows[0]["f1"])
    labels = [ABLATION_LABELS[row["variant_id"]] for row in rows[1:]]
    gains = [float(row["f1"]) - baseline_f1 for row in rows[1:]]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.bar(labels, gains, color="#E45756", width=0.6)
    ax.axhline(0, color="#222222", linewidth=0.9)
    ax.bar_label(bars, labels=[f"{value:.4f}" for value in gains], padding=3, fontsize=9)
    ax.set_ylim(min(0, min(gains) - 0.002), max(gains) + 0.004)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, "", "改进模块", "F1增益")
    for label in ax.get_xticklabels():
        label.set_rotation(15)
        label.set_ha("right")
    save_figure(fig, "fig4_9_chnsenticorp_ablation_f1_gain.png")


def read_csv_rows(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig4_10_domain_f1():
    rows = read_csv_rows(DOMAIN_METRICS_FILE)
    domain_to_f1 = {row["领域"]: float(row["F1"]) for row in rows}
    labels = DOMAIN_LABEL_ORDER
    values = [domain_to_f1[label] for label in labels]

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    bars = ax.bar(labels, values, color=["#4C78A8", "#54A24B", "#F58518"], width=0.58)
    ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=3, fontsize=9)
    ax.set_ylim(0.88, 0.98)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, "", "领域", "F1值")
    save_figure(fig, "fig4_10_improvedbert_domain_f1_comparison.png")


def plot_line_from_csv(csv_path, x_col="test_set", y_col="f1", group_col="model", title=None, filename=None):
    """Plot robustness or ablation line chart from a CSV file.

    Expected CSV columns by default:
        model,test_set,f1

    Example:
        SVM,original,0.9877
        SVM,no_emoji,0.9600
        ImprovedBert,original,0.9371
        ImprovedBert,no_emoji,0.9300
    """
    rows = read_csv_rows(csv_path)
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")

    groups = []
    x_values = []
    for row in rows:
        group = row[group_col]
        x_value = row[x_col]
        if group not in groups:
            groups.append(group)
        if x_value not in x_values:
            x_values.append(x_value)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for group in groups:
        y_values = []
        for x_value in x_values:
            matched = [row for row in rows if row[group_col] == group and row[x_col] == x_value]
            y_values.append(float(matched[0][y_col]) if matched else None)
        ax.plot(x_values, y_values, marker="o", linewidth=2.0, label=group)

    ax.set_ylim(0.0, 1.01)
    ax.grid(axis="y", alpha=0.8)
    set_text(ax, title or f"{y_col.upper()} 变化折线图", x_col, y_col.upper())
    legend_kwargs = {"frameon": False, "fontsize": 10}
    if FONT:
        legend_kwargs["prop"] = FONT
    ax.legend(**legend_kwargs)
    save_figure(fig, filename or f"{Path(csv_path).stem}_{y_col}_line.png")


def main():
    parser = argparse.ArgumentParser(description="Generate paper visualizations from experiment results.")
    parser.add_argument(
        "--fig",
        default="fig4-1",
        choices=[
            "fig4-1",
            "fig4-2",
            "fig4-3",
            "fig4-5",
            "fig4-6",
            "fig4-8",
            "fig4-9",
            "fig4-10",
            "all",
            "grouped",
            "bert",
            "line",
        ],
        help="Which figure to generate.",
    )
    parser.add_argument("--metric", default="f1", choices=METRICS, help="Metric for grouped or BERT comparison.")
    parser.add_argument("--csv", help="CSV path for line charts such as robustness or ablation experiments.")
    parser.add_argument("--x-col", default="test_set", help="X column for --fig line.")
    parser.add_argument("--y-col", default="f1", help="Y column for --fig line.")
    parser.add_argument("--group-col", default="model", help="Group column for --fig line.")
    parser.add_argument("--title", help="Title for --fig line.")
    parser.add_argument("--output", help="Output filename for --fig line.")
    args = parser.parse_args()

    apply_style()

    if args.fig == "fig4-1":
        plot_fig4_1()
    elif args.fig == "fig4-2":
        plot_metric_grouped(
            "accuracy",
            models=FIG4_1_MODELS,
            filename="fig4_2_model_accuracy_comparison.png",
            title="",
            xlabel="model",
            ylabel="Accuracy",
        )
    elif args.fig == "fig4-3":
        plot_bert_comparison(
            "f1",
            filename="fig4_3_bert_improvedbert_f1_comparison.png",
            title="",
            xlabel="数据集",
            ylabel="F1",
        )
    elif args.fig == "fig4-5":
        plot_fig4_5_robustness_f1_line()
    elif args.fig == "fig4-6":
        plot_fig4_6_robustness_drop()
    elif args.fig == "fig4-8":
        plot_fig4_8_ablation_f1()
    elif args.fig == "fig4-9":
        plot_fig4_9_ablation_f1_gain()
    elif args.fig == "fig4-10":
        plot_fig4_10_domain_f1()
    elif args.fig == "grouped":
        plot_metric_grouped(args.metric)
    elif args.fig == "bert":
        plot_bert_comparison(args.metric)
    elif args.fig == "line":
        if not args.csv:
            raise ValueError("--csv is required when --fig line is used.")
        plot_line_from_csv(args.csv, args.x_col, args.y_col, args.group_col, args.title, args.output)
    elif args.fig == "all":
        plot_fig4_1()
        plot_metric_grouped(
            "accuracy",
            models=FIG4_1_MODELS,
            filename="fig4_2_model_accuracy_comparison.png",
            title="",
            xlabel="model",
            ylabel="Accuracy",
        )
        plot_bert_comparison(
            "f1",
            filename="fig4_3_bert_improvedbert_f1_comparison.png",
            title="",
            xlabel="数据集",
            ylabel="F1",
        )
        plot_fig4_5_robustness_f1_line()
        plot_fig4_6_robustness_drop()
        plot_fig4_8_ablation_f1()
        plot_fig4_9_ablation_f1_gain()
        plot_fig4_10_domain_f1()
        plot_metric_grouped("accuracy", filename="all_models_accuracy_comparison.png")
        plot_metric_grouped("f1", filename="all_models_f1_comparison.png")
        plot_bert_comparison("f1")


if __name__ == "__main__":
    main()
