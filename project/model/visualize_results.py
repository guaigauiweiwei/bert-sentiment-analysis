# coding: UTF-8
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from common import paths


METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1"]


def collect_results(dataset_name="weibo"):
    rows = []
    for result_file in sorted(paths.RESULTS_DIR.glob(f"*_{dataset_name}_result.json")):
        with open(result_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        metrics = payload.get("metrics", {})
        row = {"model": payload.get("model", result_file.stem)}
        for metric in METRICS:
            row[metric] = metrics.get(metric)
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"未找到 {dataset_name} 数据集的实验结果JSON，请先运行实验。")
    return pd.DataFrame(rows)


def plot_metric_bars(df, dataset_name="weibo"):
    paths.ensure_dirs()
    for metric in METRICS:
        plt.figure(figsize=(9, 5))
        ordered = df.sort_values(metric, ascending=False)
        plt.bar(ordered["model"], ordered[metric])
        plt.ylim(0, 1)
        plt.title(f"{dataset_name} {metric}")
        plt.xlabel("Model")
        plt.ylabel(metric)
        plt.xticks(rotation=20)
        plt.tight_layout()
        output_file = paths.FIGURE_DIR / f"{dataset_name}_{metric}.png"
        plt.savefig(output_file, dpi=200)
        plt.close()
        print(f"Saved figure: {output_file}")


def save_summary_table(df, dataset_name="weibo"):
    output_file = paths.RESULTS_DIR / f"{dataset_name}_summary.csv"
    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"Saved summary table: {output_file}")


def main():
    df = collect_results("weibo")
    save_summary_table(df, "weibo")
    plot_metric_bars(df, "weibo")
    print(df)


if __name__ == "__main__":
    main()
