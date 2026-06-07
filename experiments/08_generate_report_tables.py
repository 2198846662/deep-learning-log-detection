from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "outputs" / "metrics"
PROCESSED_DIR = ROOT / "outputs" / "processed"


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt_float(value: object, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def fmt_pct(value: object, digits: int = 2) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def fmt_int(value: object) -> str:
    return f"{int(float(value)):,}"


def markdown_table(headers: list[str], rows: Iterable[Iterable[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def dataset_summary_table(metadata: dict, eda: dict) -> str:
    seq = metadata["sequence_length"]
    splits = metadata["splits"]
    latency = eda["latency"]
    interval = eda["time_interval"]
    rows = [
        ("总 trace 数", fmt_int(metadata["num_samples"])),
        ("Normal 数量 / 占比", f"{fmt_int(metadata['num_normal'])} / {fmt_pct(metadata['normal_ratio'])}"),
        ("Anomaly 数量 / 占比", f"{fmt_int(metadata['num_anomaly'])} / {fmt_pct(metadata['anomaly_ratio'])}"),
        ("事件模板数", metadata["num_event_templates"]),
        ("序列长度 mean / P95 / P99", f"{fmt_float(seq['mean_original'], 2)} / {fmt_int(seq['p95_original'])} / {fmt_int(seq['p99_original'])}"),
        ("最大长度 / 截断样本数", f"{seq['max_after_truncation']} / {fmt_int(seq['num_truncated'])}"),
        ("Train / Val / Test", f"{fmt_int(splits['train'])} / {fmt_int(splits['val'])} / {fmt_int(splits['test'])}"),
        ("Train / Val / Test 异常数", f"{fmt_int(splits['train_anomaly'])} / {fmt_int(splits['val_anomaly'])} / {fmt_int(splits['test_anomaly'])}"),
        ("Latency mean / P95 / P99", f"{fmt_float(latency['mean'], 2)} / {fmt_int(latency['p95'])} / {fmt_int(latency['p99'])}"),
        ("非零时间间隔 P50 / P95 / P99", f"{fmt_int(interval['nonzero_p50'])} / {fmt_int(interval['nonzero_p95'])} / {fmt_float(interval['nonzero_p99'], 2)}"),
    ]
    return markdown_table(["项目", "数值"], rows)


def top_events_table(eda: dict) -> str:
    rows = [
        (item["event"], fmt_int(item["count"]))
        for item in eda["event_frequency"]["top_events"][:10]
    ]
    return markdown_table(["事件模板", "出现次数"], rows)


def model_comparison_table(rows: list[dict[str, str]]) -> str:
    table_rows = []
    for row in rows:
        table_rows.append(
            (
                row["model"],
                row["features"],
                fmt_float(row["precision"]),
                fmt_float(row["recall"]),
                fmt_float(row["f1"]),
                fmt_float(row["pr_auc"]),
                row["fp"],
                row["fn"],
                fmt_int(row["parameter_count"]),
                fmt_float(row["training_seconds"], 2),
            )
        )
    return markdown_table(
        ["模型", "输入特征", "Precision", "Recall", "F1", "PR-AUC", "FP", "FN", "参数量", "训练秒数"],
        table_rows,
    )


def ablation_table(rows: list[dict[str, str]]) -> str:
    keep_names = {"Fusion Model", "Fusion no time/latency", "Fusion no count"}
    selected = [row for row in rows if row["model"] in keep_names]
    selected = sorted(selected, key=lambda row: float(row["f1"]), reverse=True)
    table_rows = [
        (
            row["model"],
            row["features"],
            fmt_float(row["precision"]),
            fmt_float(row["recall"]),
            fmt_float(row["f1"]),
            row["fp"],
            row["fn"],
        )
        for row in selected
    ]
    return markdown_table(
        ["模型", "保留特征", "Precision", "Recall", "F1", "FP", "FN"],
        table_rows,
    )


def robustness_table(rows: list[dict[str, str]]) -> str:
    table_rows = [
        (
            f"{float(row['train_ratio']) * 100:.0f}%",
            fmt_int(row["train_samples"]),
            fmt_int(row["train_anomalies"]),
            fmt_float(row["precision"]),
            fmt_float(row["recall"]),
            fmt_float(row["f1"]),
            fmt_float(row["pr_auc"]),
            row["fp"],
            row["fn"],
        )
        for row in rows
    ]
    return markdown_table(
        ["训练集比例", "训练样本数", "异常样本数", "Precision", "Recall", "F1", "PR-AUC", "FP", "FN"],
        table_rows,
    )


def drain_demo_table(summary: dict) -> str:
    rows = [
        (
            item["cluster_id"],
            fmt_int(item["size"]),
            item["template"],
        )
        for item in summary["top_templates"][:10]
    ]
    return markdown_table(["Cluster ID", "样本数", "Drain 解析模板"], rows)


def inference_speed_table(speed: dict) -> str:
    rows = [
        ("模型", speed["model"]),
        ("运行设备", speed["device"]),
        ("测试样本数", fmt_int(speed["test_samples"])),
        ("Batch size", speed["batch_size"]),
        ("总推理时间", f"{fmt_float(speed['total_inference_seconds'], 4)} 秒"),
        ("吞吐量", f"{fmt_float(speed['samples_per_second'], 2)} trace/s"),
        ("单条 trace 推理时间", f"{fmt_float(speed['milliseconds_per_trace'], 6)} ms"),
    ]
    return markdown_table(["项目", "数值"], rows)


def build_report() -> str:
    metadata = read_json(PROCESSED_DIR / "metadata.json")
    eda = read_json(METRICS_DIR / "eda_summary.json")
    model_rows = read_csv(METRICS_DIR / "model_comparison.csv")
    robustness_rows = read_csv(METRICS_DIR / "robustness_train_ratio_metrics.csv")
    drain_summary = read_json(METRICS_DIR / "drain_demo_summary.json")
    inference_speed = read_json(METRICS_DIR / "inference_speed.json")

    sections = [
        "# 报告表格汇总",
        "",
        "## 数据集统计",
        dataset_summary_table(metadata, eda),
        "",
        "## Top 10 事件模板频次",
        top_events_table(eda),
        "",
        "## Drain 小样本日志解析演示",
        f"解析原始 HDFS.log 前 {fmt_int(drain_summary['max_lines'])} 行，成功解析 {fmt_int(drain_summary['parsed_lines'])} 行，得到 {fmt_int(drain_summary['cluster_count'])} 个 Drain 模板簇。",
        "",
        drain_demo_table(drain_summary),
        "",
        "可写入报告的结论：Drain 能从原始日志中自动归纳出 Receiving block、PacketResponder、Received block 等模板，说明本项目使用事件模板序列作为模型输入具有明确的日志解析基础。",
        "",
        "## 主实验结果",
        model_comparison_table(model_rows),
        "",
        "可写入报告的结论：主实验中 LSTM 与 Frequency MLP 取得较高测试 F1，完整融合模型取得较高 Recall 和 PR-AUC，但阈值迁移后误报增加，说明需要结合 F1、Recall、PR-AUC 和混淆矩阵综合判断模型效果。",
        "",
        "## 消融实验结果",
        ablation_table(model_rows),
        "",
        "可写入报告的结论：去掉频次分支后 F1 降幅更明显，说明事件频次统计是 HDFS_v1 上的重要判别特征；去掉时间间隔和 Latency 后模型仍较强，说明模板频次本身已包含大量异常模式信息。",
        "",
        "## 训练集比例鲁棒性实验",
        robustness_table(robustness_rows),
        "",
        "可写入报告的结论：训练集比例降低到 30% 时模型仍保持较高 Recall 和 F1；70% 组 Recall 达到 1.0，但误报增加，说明阈值选择和采样会影响 Precision。",
        "",
        "## 推理效率",
        inference_speed_table(inference_speed),
        "",
        "可写入报告的结论：融合模型参数量较小，在 GPU 上可以实现高吞吐量批量推理，满足课程实验中的效率分析要求。",
        "",
        "## 图表清单",
        markdown_table(
            ["图表", "文件"],
            [
                ("类别分布", "outputs/figures/class_distribution.png"),
                ("序列长度分布", "outputs/figures/sequence_length_distribution.png"),
                ("事件频次分布", "outputs/figures/event_frequency.png"),
                ("Latency 分布", "outputs/figures/latency_distribution.png"),
                ("时间间隔分布", "outputs/figures/time_interval_distribution.png"),
                ("四模型训练/验证 loss 总览", "outputs/figures/loss_curves_all_models.png"),
                ("Frequency MLP loss 曲线", "outputs/figures/loss_curve_frequency_mlp.png"),
                ("Manual RNN loss 曲线", "outputs/figures/loss_curve_manual_rnn.png"),
                ("LSTM baseline loss 曲线", "outputs/figures/loss_curve_lstm_baseline.png"),
                ("Fusion model loss 曲线", "outputs/figures/loss_curve_fusion_model.png"),
            ],
        ),
        "",
    ]
    return "\n".join(sections)


def main() -> None:
    output_path = METRICS_DIR / "report_tables.md"
    output_path.write_text(build_report(), encoding="utf-8")
    print(f"wrote {output_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
