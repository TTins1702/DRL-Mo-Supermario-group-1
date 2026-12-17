"""So sánh nhiều lần chạy thí nghiệm (progress.csv + ket-qua-*.json) và vẽ biểu đồ chồng 6 đường cong.

Ví dụ:
    python -m scripts.compare_exp \
        --runs runs/ablation/gamma090_seed1 runs/exp/a1_no_norm_reward runs/exp/a3_heavy_death \
               runs/exp/a7_actions_right_only runs/exp/a8_actions_complex \
        --max-steps 1000000 \
        --out-plot reports/exp/group_a_comparison.png \
        --out-md reports/exp/group_a_summary.md \
        --out-csv reports/exp/group_a_summary.csv
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_report import _ema, _read_progress_csv, _save_fig, _style_axis

COMPARE_METRICS = [
    ("ep_return", "Episode Return"),
    ("x_pos", "Mean x_pos"),
    ("flag_rate", "Flag Rate (100-ep)"),
    ("entropy", "Policy Entropy"),
    ("value_loss", "Value Loss"),
    ("approx_kl", "Approx KL"),
]

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#8c564b", "#e377c2"]


def _filter_max_steps(data, max_steps):
    if max_steps is None:
        return data
    mask = data["global_step"] <= float(max_steps)
    if not mask.any():
        return data
    return {k: v[mask] for k, v in data.items()}


def _metric_at_step(data, col, target_step):
    if col not in data:
        return float("nan")
    steps = data["global_step"]
    vals = data[col]
    mask = np.isfinite(steps) & np.isfinite(vals)
    if not mask.any():
        return float("nan")
    s, v = steps[mask], vals[mask]
    if target_step > s[-1] + 50_000:
        return float("nan")
    idx = int(np.argmin(np.abs(s - target_step)))
    return float(v[idx])


def _first_step_reaching(data, col, threshold):
    if col not in data:
        return float("nan")
    steps = data["global_step"]
    vals = data[col]
    mask = np.isfinite(steps) & np.isfinite(vals) & (vals >= threshold)
    if not mask.any():
        return float("nan")
    return float(steps[mask][0])


def _load_eval_json(run_dir):
    candidates = sorted(Path(run_dir).glob("ket-qua-*.json"))
    if not candidates:
        return None
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def _fmt(val, fmt_str="{:.3f}"):
    if val is None or not np.isfinite(val):
        return "-"
    return fmt_str.format(val)


def summarize_runs(run_dirs, labels=None, max_steps=None):
    rows = []
    loaded = []
    for i, raw_dir in enumerate(run_dirs):
        run_path = Path(raw_dir)
        csv_path = run_path / "progress.csv"
        if not csv_path.exists():
            print(f"[warn] Bỏ qua {run_path} (không tìm thấy progress.csv)")
            continue
        label = labels[i] if labels and i < len(labels) else run_path.name
        data = _filter_max_steps(_read_progress_csv(csv_path), max_steps)
        loaded.append((label, data))

        steps = data["global_step"]
        last_step = float(steps[-1]) if len(steps) else float("nan")
        mean_sps = float(np.nanmean(data["sps"])) if "sps" in data else float("nan")
        flag_05m = _metric_at_step(data, "flag_rate", 500_000)
        flag_10m = _metric_at_step(data, "flag_rate", 1_000_000)
        step_08 = _first_step_reaching(data, "flag_rate", 0.8)
        final_vloss = float(data["value_loss"][-1]) if "value_loss" in data else float("nan")
        final_ent = float(data["entropy"][-1]) if "entropy" in data else float("nan")

        ev = _load_eval_json(run_path)
        eval_flag = float(ev["flag_rate"]) if ev and "flag_rate" in ev else float("nan")
        eval_x = float(ev["mean_x_pos"]) if ev and "mean_x_pos" in ev else float("nan")

        rows.append(
            {
                "run": label,
                "steps": int(last_step) if np.isfinite(last_step) else 0,
                "mean_sps": mean_sps,
                "flag_05m": flag_05m,
                "flag_10m": flag_10m,
                "step_reach_08": step_08,
                "eval_flag_20": eval_flag,
                "eval_mean_x": eval_x,
                "final_value_loss": final_vloss,
                "final_entropy": final_ent,
            }
        )
    return rows, loaded


def format_markdown_table(rows):
    header = (
        "| Run | Steps | Mean SPS | Flag @ 0.5M | Flag @ 1.0M | Bước đạt 0.8 | "
        "Eval Flag (20ep) | Eval Mean X | Final Value Loss | Final Entropy |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        reach = "-" if not np.isfinite(r["step_reach_08"]) else f"{r['step_reach_08'] / 1e6:.2f}M"
        lines.append(
            f"| `{r['run']}` | {r['steps']:,} | {_fmt(r['mean_sps'], '{:.1f}')} | "
            f"{_fmt(r['flag_05m'], '{:.2f}')} | {_fmt(r['flag_10m'], '{:.2f}')} | {reach} | "
            f"{_fmt(r['eval_flag_20'], '{:.2f}')} | {_fmt(r['eval_mean_x'], '{:.1f}')} | "
            f"{_fmt(r['final_value_loss'], '{:.4f}')} | {_fmt(r['final_entropy'], '{:.3f}')} |"
        )
    return "\n".join(lines)


def plot_multi_run_comparison(loaded, out_path, ema_alpha=0.15, title=None):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), constrained_layout=True)

    for ax, (col, label) in zip(axes.flat, COMPARE_METRICS):
        _style_axis(ax, label, label)
        has_any = False
        for i, (run_label, data) in enumerate(loaded):
            if col not in data:
                continue
            steps = data["global_step"]
            vals = data[col]
            mask = np.isfinite(steps) & np.isfinite(vals)
            if not mask.any():
                continue
            color = PALETTE[i % len(PALETTE)]
            smooth = _ema(vals[mask], alpha=ema_alpha)
            ax.plot(steps[mask], vals[mask], color=color, alpha=0.14, linewidth=0.9)
            ax.plot(steps[mask], smooth, color=color, linewidth=2.0, label=run_label)
            has_any = True

        if col == "flag_rate":
            ax.axhline(0.8, color="black", linestyle=":", linewidth=1.2, label="Mốc 0.8")
            ax.set_ylim(-0.05, 1.05)
        if col == "value_loss" and has_any:
            ax.set_yscale("symlog", linthresh=0.1)

        if has_any:
            ax.legend(loc="best", fontsize=8, frameon=False)
        else:
            ax.text(0.5, 0.5, f"Missing: {col}", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle(title or "So sánh thí nghiệm Nhóm A (EMA smoothing)", fontsize=13, fontweight="bold")
    return _save_fig(fig, out_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True, help="Danh sách thư mục run chứa progress.csv")
    p.add_argument("--labels", nargs="*", default=None, help="Nhãn tùy chọn cho từng run")
    p.add_argument("--max-steps", type=int, default=None, help="Cắt trục bước tối đa (vd: 1000000)")
    p.add_argument("--ema-alpha", type=float, default=0.15)
    p.add_argument("--title", default=None)
    p.add_argument("--out-plot", default="reports/exp/group_a_comparison.png")
    p.add_argument("--out-md", default=None)
    p.add_argument("--out-csv", default=None)
    args = p.parse_args(argv)

    rows, loaded = summarize_runs(args.runs, labels=args.labels, max_steps=args.max_steps)
    if not loaded:
        raise SystemExit("Không có run hợp lệ nào để so sánh.")

    md = format_markdown_table(rows)
    print("\n" + md + "\n")

    plot_path = plot_multi_run_comparison(loaded, args.out_plot, ema_alpha=args.ema_alpha, title=args.title)
    print(f"Đã lưu biểu đồ: {plot_path}")

    if args.out_md:
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md + "\n", encoding="utf-8")
        print(f"Đã lưu bảng Markdown: {md_path}")

    if args.out_csv:
        csv_path = Path(args.out_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Đã lưu bảng CSV: {csv_path}")


if __name__ == "__main__":
    main()
