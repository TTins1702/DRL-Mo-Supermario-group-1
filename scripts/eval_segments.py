"""Đánh giá phân đoạn (segment analysis) cho các checkpoint PPO trên World 8-1 (hoặc màn bất kỳ).

Không sửa mario_ppo/evaluate.py; tái sử dụng make_env(..., eval_mode=True) và load_model().

Ví dụ chạy:
    python -m scripts.eval_segments \
        --ckpts runs/d_8-1_seed1/checkpoints/step_002002944.pt \
                runs/d_8-1_seed1/checkpoints/step_004001792.pt \
                runs/d_8-1_seed1/checkpoints/step_006000640.pt \
                runs/d_8-1_seed1/checkpoints/step_007503872.pt \
                runs/d_8-1_seed1/checkpoints/step_008003584.pt \
        --level 8-1 --episodes 100 --seed 2026 \
        --milestones 3800 4700 5650 \
        --train-milestones runs/d_8-1_seed1/train_milestones.csv \
        --check-greedy --multi-seed 2027 2028 2029 2030 2031 \
        --fail-video reports/exp/8-1_segments/fail_8m.mp4 \
        --out-dir reports/exp/8-1_segments
"""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PIPE_JUMP_THRESHOLD = 80
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]


def _format_step_label(global_step):
    m = global_step / 1_000_000.0
    if abs(m - round(m)) < 0.08:
        return f"{round(m):.0f}M"
    return f"{m:.1f}M"


def _action_label(action_names, action_id):
    if 0 <= action_id < len(action_names):
        return "+".join(action_names[action_id])
    return str(action_id)


def _act(model, obs, greedy=False):
    if not greedy:
        action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
        return int(action)
    device = next(model.parameters()).device
    with torch.no_grad():
        logits, _ = model(torch.as_tensor(np.asarray(obs)[None]).to(device))
        return int(torch.argmax(logits, dim=-1).item())


def compute_segment_stats(episodes_data, milestones):
    """Tính tỉ lệ đến đoạn và tỉ lệ vượt có điều kiện trên tuyến chính (route == 'main')."""
    total = len(episodes_data)
    main_eps = [e for e in episodes_data if e.get("route", "main") == "main"]
    pipe_eps = [e for e in episodes_data if e.get("route", "main") == "pipe"]
    n_main = len(main_eps)

    reach = []
    for m in milestones:
        cnt = sum(1 for e in main_eps if e["max_x"] >= m)
        reach.append({
            "milestone": int(m),
            "reached": cnt,
            "total": n_main,
            "rate": (cnt / n_main) if n_main > 0 else float("nan"),
        })
    flag_cnt = sum(1 for e in main_eps if e["flag_get"])
    reach.append({
        "milestone": "flag",
        "reached": flag_cnt,
        "total": n_main,
        "rate": (flag_cnt / n_main) if n_main > 0 else float("nan"),
    })

    segments = []
    # Đoạn 1: 0 -> m1
    bounds = [(0, milestones[0])]
    for i in range(len(milestones) - 1):
        bounds.append((milestones[i], milestones[i + 1]))
    bounds.append((milestones[-1], "flag"))

    for idx, (lo, hi) in enumerate(bounds, start=1):
        if lo == 0:
            entered = main_eps
        else:
            entered = [e for e in main_eps if e["max_x"] >= lo]
        if hi == "flag":
            passed = [e for e in entered if e["flag_get"]]
            name = f"Đoạn {idx} ({lo}->Cờ)"
        else:
            passed = [e for e in entered if e["max_x"] >= hi]
            name = f"Đoạn {idx} ({lo}->{hi})"
        n_in = len(entered)
        n_ok = len(passed)
        segments.append({
            "name": name,
            "start": lo,
            "end": hi,
            "entered": n_in,
            "passed": n_ok,
            "cond_rate": (n_ok / n_in) if n_in > 0 else float("nan"),
        })

    return {
        "total_episodes": total,
        "main_episodes": n_main,
        "pipe_episodes": len(pipe_eps),
        "flag_count_all": sum(1 for e in episodes_data if e["flag_get"]),
        "flag_rate_all": (sum(1 for e in episodes_data if e["flag_get"]) / total) if total > 0 else float("nan"),
        "mean_end_x": float(np.mean([e["end_x"] for e in episodes_data])) if total > 0 else float("nan"),
        "mean_max_x": float(np.mean([e["max_x"] for e in episodes_data])) if total > 0 else float("nan"),
        "reach": reach,
        "segments": segments,
    }


def eval_checkpoint_segments(
    ckpt_path,
    level,
    episodes=100,
    seed=2026,
    max_steps=3000,
    max_noop=30,
    milestones=(3800, 4700, 5650),
    greedy=False,
    record_traces=False,
    trace_window_x=(5350, 5650),
    fail_video=None,
    max_pass_traces=5,
    max_fail_traces=10,
    device="cpu",
):
    from mario_ppo.env import make_env
    from mario_ppo.evaluate import NOOP, load_model
    from mario_ppo.wrappers import ACTION_SETS

    model, ck = load_model(ckpt_path, device=device)
    cfg = ck["config"]
    env_cfg = cfg["env"]
    action_names = ACTION_SETS[env_cfg["actions"]]
    global_step = int(ck.get("global_step", 0))

    rng = np.random.default_rng(seed)
    noops = [int(n) for n in rng.integers(0, max_noop + 1, size=episodes)]
    need_video = fail_video is not None
    env = make_env(level, **dict(env_cfg, eval_mode=True, record_frames=need_video))
    model.eval()
    torch.manual_seed(seed)

    episodes_data = []
    fail_traces = []
    pass_traces = []
    saved_fail_frames = None
    saved_fail_meta = None
    win_lo, win_hi = int(trace_window_x[0]), int(trace_window_x[1])

    try:
        for i, n in enumerate(noops):
            obs, info = env.reset(seed=seed + i)
            done, steps = False, 0
            x_cur = int(info.get("x_pos", 0))
            max_x = x_cur
            prev_x = x_cur
            route = "main"

            for _ in range(n):
                obs, _, term, trunc, info = env.step(NOOP)
                x_cur = int(info.get("x_pos", x_cur))
                max_x = max(max_x, x_cur)
                prev_x = x_cur
                if term or trunc:
                    done = True
                    break

            recent_buf = deque(maxlen=40) if record_traces else None
            window_buf = [] if record_traces else None

            while not done and steps < max_steps:
                act_id = _act(model, obs, greedy=greedy)
                obs, _, term, trunc, info = env.step(act_id)
                x_cur = int(info.get("x_pos", x_cur))
                y_cur = int(info.get("y_pos", 0))
                if abs(x_cur - prev_x) > PIPE_JUMP_THRESHOLD:
                    route = "pipe"
                prev_x = x_cur
                max_x = max(max_x, x_cur)
                steps += 1
                done = term or trunc

                if record_traces:
                    rec = {
                        "step": steps,
                        "x_pos": x_cur,
                        "y_pos": y_cur,
                        "action": act_id,
                        "action_str": _action_label(action_names, act_id),
                    }
                    recent_buf.append(rec)
                    if win_lo <= x_cur <= win_hi and len(window_buf) < 80:
                        window_buf.append(rec)

            flag_get = bool(info.get("flag_get", False))
            ep_info = {
                "episode": i,
                "noop_steps": n,
                "steps": steps,
                "end_x": x_cur,
                "max_x": max_x,
                "flag_get": flag_get,
                "route": route,
            }
            episodes_data.append(ep_info)

            if record_traces:
                if not flag_get and len(fail_traces) < max_fail_traces:
                    fail_traces.append({**ep_info, "last_steps": list(recent_buf)})
                elif flag_get and window_buf and len(pass_traces) < max_pass_traces:
                    pass_traces.append({**ep_info, "window_steps": window_buf})

            if need_video and saved_fail_frames is None and not flag_get:
                saved_fail_frames = list(env.get_wrapper_attr("frames"))
                saved_fail_meta = ep_info
    finally:
        env.close()

    video_saved = None
    if need_video and saved_fail_frames:
        import imageio.v3 as iio

        vp = Path(fail_video)
        vp.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(vp, np.stack(saved_fail_frames), fps=60, codec="libx264")
        video_saved = {"path": str(vp), "episode_meta": saved_fail_meta}

    stats = compute_segment_stats(episodes_data, milestones)
    return {
        "checkpoint": str(ckpt_path),
        "global_step": global_step,
        "label": _format_step_label(global_step),
        "seed": int(seed),
        "greedy": bool(greedy),
        "stats": stats,
        "episodes": episodes_data,
        "fail_traces": fail_traces,
        "pass_traces": pass_traces,
        "fail_video": video_saved,
    }


def _pct(val):
    if val is None or not np.isfinite(val):
        return "-"
    return f"{val * 100:.1f}%"


def _load_train_milestones(csv_path, milestones):
    path = Path(csv_path)
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            eps = int(r["episodes"])
            flags = int(r["flags"])
            reaches = [int(r[f"reach_{m}"]) for m in milestones]
            seg_rates = []
            # Đoạn 1: 0 -> m1
            seg_rates.append((reaches[0], eps, (reaches[0] / eps) if eps > 0 else float("nan")))
            for i in range(len(milestones) - 1):
                n_in, n_ok = reaches[i], reaches[i + 1]
                seg_rates.append((n_ok, n_in, (n_ok / n_in) if n_in > 0 else float("nan")))
            # Đoạn cuối: m_last -> flag
            n_in = reaches[-1]
            seg_rates.append((flags, n_in, (flags / n_in) if n_in > 0 else float("nan")))
            rows.append({
                "step_start": int(r["step_start"]),
                "step_end": int(r["step_end"]),
                "episodes": eps,
                "flags": flags,
                "reaches": reaches,
                "segments": seg_rates,
            })
    return rows


def format_summary_markdown(eval_runs, milestones, greedy_cmp=None, multi_seed_res=None, train_rows=None):
    lines = ["# Đánh giá phân đoạn World 8-1 (Segment Analysis)", ""]

    # 1. Tỉ lệ đến đoạn (main route)
    lines.append("## 1. Tỉ lệ đến từng mốc (tuyến chính)")
    ms_headers = [f"M{i+1} (`x>={m}`)" for i, m in enumerate(milestones)] + ["Cờ đích"]
    lines.append("| Checkpoint | Flag (tất cả) | Tuyến chính / Ống tắt | " + " | ".join(ms_headers) + " | Mean `max_x` | Mean `end_x` |")
    lines.append("|---|---:|---:|" + "---:|" * len(ms_headers) + "---:|---:|")
    for r in eval_runs:
        s = r["stats"]
        rcells = [f"{x['reached']}/{x['total']} ({_pct(x['rate'])})" for x in s["reach"]]
        lines.append(
            f"| `{r['label']}` (`{r['global_step']:,}`) | "
            f"{s['flag_count_all']}/{s['total_episodes']} ({_pct(s['flag_rate_all'])}) | "
            f"{s['main_episodes']} / {s['pipe_episodes']} | "
            + " | ".join(rcells)
            + f" | {s['mean_max_x']:.1f} | {s['mean_end_x']:.1f} |"
        )
    lines.append("")

    # 2. Tỉ lệ vượt có điều kiện
    lines.append("## 2. Tỉ lệ vượt khi đã đến đầu đoạn (tuyến chính)")
    seg_headers = [seg["name"] for seg in eval_runs[0]["stats"]["segments"]]
    lines.append("| Checkpoint | " + " | ".join(seg_headers) + " |")
    lines.append("|---|" + "---:|" * len(seg_headers))
    for r in eval_runs:
        scells = [f"{seg['passed']}/{seg['entered']} ({_pct(seg['cond_rate'])})" for seg in r["stats"]["segments"]]
        lines.append(f"| `{r['label']}` (`{r['global_step']:,}`) | " + " | ".join(scells) + " |")
    lines.append("")

    # 3. Dữ liệu train_milestones.csv (nếu có)
    if train_rows:
        lines.append("## 3. Tỉ lệ vượt có điều kiện trong lúc train (`train_milestones.csv`)")
        lines.append("| Cửa sổ bước | Tổng lượt | " + " | ".join(seg_headers) + " |")
        lines.append("|---|---:|" + "---:|" * len(seg_headers))
        for tr in train_rows:
            scells = [f"{ok}/{inn} ({_pct(rate)})" for ok, inn, rate in tr["segments"]]
            lines.append(
                f"| `{tr['step_start']/1e6:.2f}M-{tr['step_end']/1e6:.2f}M` | {tr['episodes']} | "
                + " | ".join(scells) + " |"
            )
        lines.append("")

    # 4. Đối chiếu sample vs argmax ở checkpoint cuối
    if greedy_cmp:
        lines.append("## 4. Đối chiếu `sample` và `argmax` tại checkpoint cuối")
        lines.append("| Chế độ | Seed | Số lượt | Chạm cờ | Mean `max_x` | Mean `end_x` |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for key in ("sample", "greedy"):
            g = greedy_cmp[key]
            gs = g["stats"]
            lines.append(
                f"| `{key}` | {g['seed']} | {gs['total_episodes']} | "
                f"{gs['flag_count_all']}/{gs['total_episodes']} ({_pct(gs['flag_rate_all'])}) | "
                f"{gs['mean_max_x']:.1f} | {gs['mean_end_x']:.1f} |"
            )
        lines.append("")

    # 5. Đánh giá đa seed
    if multi_seed_res:
        lines.append("## 5. Kiểm chứng đa seed tại checkpoint cuối (20 lượt/seed)")
        lines.append("| Seed | Chạm cờ | Tỉ lệ | Mean `end_x` |")
        lines.append("|---:|---:|---:|---:|")
        rates = []
        for mr in multi_seed_res:
            ms = mr["stats"]
            rates.append(ms["flag_rate_all"])
            lines.append(
                f"| {mr['seed']} | {ms['flag_count_all']}/{ms['total_episodes']} | "
                f"{_pct(ms['flag_rate_all'])} | {ms['mean_end_x']:.1f} |"
            )
        lines.append("")
        lines.append(
            f"**Tổng hợp ({len(rates)} seed):** trung bình `{np.mean(rates):.3f} ± {np.std(rates):.3f}` "
            f"(`{sum(m['stats']['flag_count_all'] for m in multi_seed_res)}/{sum(m['stats']['total_episodes'] for m in multi_seed_res)}` lượt)."
        )
        lines.append("")

    # 6. Trace hành động quanh nút thắt ở checkpoint cuối
    last_run = eval_runs[-1]
    if last_run["fail_traces"] or last_run["pass_traces"]:
        lines.append(f"## 6. Chuỗi hành động quanh điểm nghẽn (checkpoint `{last_run['label']}`)")
        if last_run["fail_traces"]:
            lines.append("### Lượt thất bại (15 bước cuối trước khi dừng)")
            for ft in last_run["fail_traces"][:5]:
                tail = ft["last_steps"][-15:]
                seq = " → ".join(f"{t['x_pos']},{t['y_pos']}:{t['action_str']}" for t in tail)
                lines.append(f"- Ep `{ft['episode']}` (`noop={ft['noop_steps']}`, `end_x={ft['end_x']}`, `step={ft['steps']}`): `{seq}`")
            lines.append("")
        if last_run["pass_traces"]:
            lines.append("### Lượt thành công đi qua cửa sổ `trace_window_x` (tối đa 3 lượt mẫu, 15 bước đầu trong cửa sổ)")
            for pt in last_run["pass_traces"][:3]:
                head = pt["window_steps"][:15]
                seq = " → ".join(f"{t['x_pos']},{t['y_pos']}:{t['action_str']}" for t in head)
                lines.append(f"- Ep `{pt['episode']}` (`noop={pt['noop_steps']}`, `step={pt['steps']}`): `{seq}`")
            lines.append("")

    return "\n".join(lines)


def plot_segment_curves(eval_runs, milestones, out_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)
    x_idx = np.arange(len(eval_runs))
    x_labels = [r["label"] for r in eval_runs]
    n_segs = len(eval_runs[0]["stats"]["segments"])

    for s_i in range(n_segs):
        seg_name = eval_runs[0]["stats"]["segments"][s_i]["name"]
        ys = [r["stats"]["segments"][s_i]["cond_rate"] for r in eval_runs]
        counts = [f"{r['stats']['segments'][s_i]['passed']}/{r['stats']['segments'][s_i]['entered']}" for r in eval_runs]
        color = PALETTE[s_i % len(PALETTE)]
        ax1.plot(x_idx, ys, marker="o", linewidth=2.1, color=color, label=seg_name)
        for xi, yi, txt in zip(x_idx, ys, counts):
            if np.isfinite(yi):
                offset = 0.035 if (s_i % 2 == 0) else -0.055
                ax1.text(xi, np.clip(yi + offset, 0.02, 1.03), txt, ha="center", va="center", fontsize=7.5, color=color)

    ax1.set_title("Tỉ lệ vượt khi đã đến đầu đoạn (kèm tử/mẫu)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Checkpoint")
    ax1.set_ylabel("Tỉ lệ vượt có điều kiện")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(-0.04, 1.10)
    ax1.axhline(0.8, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8, frameon=False)

    n_ms = len(eval_runs[0]["stats"]["reach"])
    for m_i in range(n_ms):
        m_val = eval_runs[0]["stats"]["reach"][m_i]["milestone"]
        m_label = "Cờ đích" if m_val == "flag" else f"M{m_i+1} (x>={m_val})"
        ys = [r["stats"]["reach"][m_i]["rate"] for r in eval_runs]
        counts = [f"{r['stats']['reach'][m_i]['reached']}/{r['stats']['reach'][m_i]['total']}" for r in eval_runs]
        color = PALETTE[m_i % len(PALETTE)]
        ax2.plot(x_idx, ys, marker="s", linewidth=2.1, color=color, label=m_label)
        for xi, yi, txt in zip(x_idx, ys, counts):
            if np.isfinite(yi):
                offset = 0.03 if (m_i % 2 == 0) else -0.05
                ax2.text(xi, np.clip(yi + offset, 0.02, 1.03), txt, ha="center", va="center", fontsize=7.5, color=color)

    ax2.set_title("Tỉ lệ đến từng mốc trên tuyến chính (cùng 100 lượt)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Checkpoint")
    ax2.set_ylabel("Tỉ lệ đến mốc")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(-0.04, 1.10)
    ax2.axhline(0.8, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8, frameon=False)

    fig.suptitle(f"Phân tích tiến độ học theo đoạn — World 8-1 ({eval_runs[0]['stats']['total_episodes']} lượt/ckpt, seed={eval_runs[0]['seed']})", fontsize=12.5, fontweight="bold")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_train_segments(train_rows, milestones, out_path):
    if not train_rows:
        return None
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    x_idx = np.arange(len(train_rows))
    x_labels = [f"{r['step_start']/1e6:.1f}-{r['step_end']/1e6:.1f}M" for r in train_rows]
    seg_names = [f"Đoạn 1 (0->{milestones[0]})"]
    for i in range(len(milestones) - 1):
        seg_names.append(f"Đoạn {i+2} ({milestones[i]}->{milestones[i+1]})")
    seg_names.append(f"Đoạn {len(milestones)+1} ({milestones[-1]}->Cờ)")

    for s_i, seg_name in enumerate(seg_names):
        ys = [r["segments"][s_i][2] for r in train_rows]
        txts = [f"{r['segments'][s_i][0]}/{r['segments'][s_i][1]}" for r in train_rows]
        color = PALETTE[s_i % len(PALETTE)]
        ax.plot(x_idx, ys, marker="o", linewidth=2.1, color=color, label=seg_name)
        for xi, yi, txt in zip(x_idx, ys, txts):
            if np.isfinite(yi):
                offset = 0.03 if (s_i % 2 == 0) else -0.045
                ax.text(xi, np.clip(yi + offset, 0.02, 1.03), txt, ha="center", va="center", fontsize=7.5, color=color)

    ax.set_title("Tỉ lệ vượt có điều kiện của từng đoạn trong lúc train (5.5M -> 8.0M)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Cửa sổ bước huấn luyện")
    ax.set_ylabel("Tỉ lệ vượt có điều kiện")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0.35, 1.08)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpts", nargs="+", required=True, help="Danh sách checkpoint .pt")
    p.add_argument("--level", default="8-1")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--max-noop", type=int, default=30)
    p.add_argument("--milestones", nargs="+", type=int, default=[3800, 4700, 5650])
    p.add_argument("--train-milestones", default=None, help="Đường dẫn tới train_milestones.csv")
    p.add_argument("--check-greedy", action="store_true", help="So sánh argmax vs sample trên 20 lượt ở ckpt cuối")
    p.add_argument("--multi-seed", nargs="*", type=int, default=None, help="Danh sách seed độc lập (20 lượt/seed)")
    p.add_argument("--trace-window-x", nargs=2, type=int, default=[5350, 5650])
    p.add_argument("--fail-video", default=None, help="Lưu video .mp4 lượt thất bại đầu tiên ở ckpt cuối")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="reports/exp/8-1_segments")
    args = p.parse_args(argv)

    milestones = sorted(int(m) for m in args.milestones)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_runs = []
    for i, ckpt in enumerate(args.ckpts):
        is_last = i == len(args.ckpts) - 1
        print(f"[eval_segments] {ckpt} ({args.episodes} lượt, seed={args.seed})...", flush=True)
        res = eval_checkpoint_segments(
            ckpt,
            level=args.level,
            episodes=args.episodes,
            seed=args.seed,
            max_steps=args.max_steps,
            max_noop=args.max_noop,
            milestones=milestones,
            greedy=False,
            record_traces=is_last,
            trace_window_x=tuple(args.trace_window_x),
            fail_video=(args.fail_video if is_last else None),
            device=args.device,
        )
        s = res["stats"]
        print(
            f"  -> {res['label']} (step {res['global_step']:,}): flag {s['flag_count_all']}/{s['total_episodes']} "
            f"({_pct(s['flag_rate_all'])}), main={s['main_episodes']}, pipe={s['pipe_episodes']}",
            flush=True,
        )
        eval_runs.append(res)

    last_ckpt = args.ckpts[-1]
    greedy_cmp = None
    if args.check_greedy:
        print(f"[check_greedy] So sánh sample vs argmax trên 20 lượt seed={args.seed}...", flush=True)
        sample_20 = eval_checkpoint_segments(
            last_ckpt, args.level, episodes=20, seed=args.seed, max_steps=args.max_steps,
            max_noop=args.max_noop, milestones=milestones, greedy=False, device=args.device,
        )
        greedy_20 = eval_checkpoint_segments(
            last_ckpt, args.level, episodes=20, seed=args.seed, max_steps=args.max_steps,
            max_noop=args.max_noop, milestones=milestones, greedy=True, device=args.device,
        )
        greedy_cmp = {"sample": sample_20, "greedy": greedy_20}
        print(
            f"  -> sample: {sample_20['stats']['flag_count_all']}/20 | "
            f"greedy: {greedy_20['stats']['flag_count_all']}/20",
            flush=True,
        )

    multi_seed_res = None
    if args.multi_seed:
        multi_seed_res = []
        for sd in args.multi_seed:
            print(f"[multi_seed] seed={sd} (20 lượt)...", flush=True)
            mr = eval_checkpoint_segments(
                last_ckpt, args.level, episodes=20, seed=sd, max_steps=args.max_steps,
                max_noop=args.max_noop, milestones=milestones, greedy=False, device=args.device,
            )
            print(f"  -> seed={sd}: {mr['stats']['flag_count_all']}/20 ({_pct(mr['stats']['flag_rate_all'])})", flush=True)
            multi_seed_res.append(mr)

    train_rows = _load_train_milestones(args.train_milestones, milestones) if args.train_milestones else []

    raw_payload = {
        "level": args.level,
        "seed": args.seed,
        "episodes": args.episodes,
        "milestones": milestones,
        "eval_runs": eval_runs,
        "greedy_comparison": greedy_cmp,
        "multi_seed": multi_seed_res,
        "train_milestones": train_rows,
    }
    raw_path = out_dir / "segments_raw.json"
    raw_path.write_text(json.dumps(raw_payload, indent=1, ensure_ascii=False), encoding="utf-8")

    md = format_summary_markdown(eval_runs, milestones, greedy_cmp=greedy_cmp, multi_seed_res=multi_seed_res, train_rows=train_rows)
    md_path = out_dir / "segments_summary.md"
    md_path.write_text(md + "\n", encoding="utf-8")

    plot_path = plot_segment_curves(eval_runs, milestones, out_dir / "segments_conditional_pass.png")
    train_plot_path = plot_train_segments(train_rows, milestones, out_dir / "train_vs_eval_segments.png") if train_rows else None

    print("\n" + md + "\n")
    print(f"Đã lưu: {raw_path}")
    print(f"Đã lưu: {md_path}")
    print(f"Đã lưu: {plot_path}")
    if train_plot_path:
        print(f"Đã lưu: {train_plot_path}")


if __name__ == "__main__":
    main()
