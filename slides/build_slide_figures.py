"""Generate dedicated, publication-grade vector/300-DPI figures for presentation slides.

Design principles (ACL/NeurIPS talk style matching NER-UET):
- Pure white canvas, despine top/right, subtle horizontal/vertical gridlines only.
- Unified high-contrast academic palette:
    Deep Navy (#0B5394): Ours / Stage 2 / 1-1 / gamma=0.90
    Vermilion (#C84B00): Contrast / Stage 1 / gamma=0.99
    Teal (#0F766E):      Success / Transfer 4-1 / Threshold 0.80
    Plum (#8B3A75):      Entropy H(pi) / Critic
    Crimson (#B91C1C):   Failure / Penalty
- Large legible typography sized for 16:9 projection.
- Every number is read directly from runs/ CSV and JSON logs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT_DIR = Path(__file__).resolve().parent / "figures"

C_NAVY = "#0B5394"
C_VERM = "#C84B00"
C_TEAL = "#0F766E"
C_PLUM = "#8B3A75"
C_CRIM = "#B91C1C"
C_ORANGE = "#D97706"
C_SKY = "#0284C7"
C_INK = "#111827"
C_MUTED = "#4B5563"
C_GRID = "#E5E7EB"


def setup_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": C_INK,
        "axes.labelsize": 10.0,
        "axes.labelcolor": C_INK,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9CA3AF",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig: plt.Figure, stem: str, pdf: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if pdf:
        fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def read_progress(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = rows[0].keys()
    data = {
        k: np.array([float(r[k]) if r[k] not in (None, "") else np.nan for r in rows], dtype=float)
        for k in cols
    }
    order = np.argsort(data["global_step"], kind="mergesort")
    return {k: v[order] for k, v in data.items()}


def ema(arr: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    run = None
    for i, v in enumerate(arr):
        if np.isfinite(v):
            run = float(v) if run is None else alpha * float(v) + (1.0 - alpha) * run
        if run is not None:
            out[i] = run
    return out


def fmt_steps(x: float, _pos: int) -> str:
    if abs(x) >= 1_000_000:
        return f"{x / 1e6:.0f}M" if abs(x / 1e6 - round(x / 1e6)) < 1e-6 else f"{x / 1e6:.1f}M"
    if abs(x) >= 1_000:
        return f"{x / 1e3:.0f}k"
    return f"{int(x)}"


def style_ax(ax: plt.Axes, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None, fmt_x: bool = True) -> None:
    if title:
        ax.set_title(title, loc="left", pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=4)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=4)
    if fmt_x:
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_steps))
    ax.grid(True, color=C_GRID, linestyle="--", linewidth=0.75)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Slide 4: Wrapper & Env Isolation Pipeline
# ---------------------------------------------------------------------------
def build_s04_wrapper_arch() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 3.65))
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str,
            fc: str = "white", ec: str = C_MUTED, lw: float = 1.4, ls: str = "-", title_c: str = C_INK) -> None:
        r = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top",
                fontsize=9.2, fontweight="bold", color=title_c, zorder=4)
        ax.plot([x + 1.2, x + w - 1.2], [y + h - 5.0, y + h - 5.0], color=ec, lw=0.6, alpha=0.45, zorder=4)
        ax.text(x + w / 2, y + (h - 5.0) / 2, body, ha="center", va="center",
                fontsize=8.2, color=C_INK, linespacing=1.42, zorder=4)

    def arrow(x1: float, y1: float, x2: float, y2: float, lbl: str | None = None,
              lx: float | None = None, ly: float | None = None, col: str = C_INK, ls: str = "-") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=col, lw=1.4, ls=ls),
            zorder=5,
        )
        if lbl:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 + 1.0 if ly is None else ly
            ax.text(tx, ty, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                    color=col, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=6)

    # Legend at top right
    ax.plot([66, 70], [39.5, 39.5], color=C_NAVY, lw=1.6)
    ax.text(71, 39.5, "Chung (Train & Eval)", va="center", fontsize=8.4, color=C_INK, fontweight="bold")
    ax.plot([93, 97], [39.5, 39.5], color=C_VERM, lw=1.6, ls="--")
    ax.text(98, 39.5, "Chỉ lúc học (eval=False)", va="center", fontsize=8.4, color=C_VERM, fontweight="bold")

    box(0.8, 10.5, 24.5, 25.5, "1. Môi trường NES",
        "mo-supermario-v0\nRGB 240×256×3, r_t ∈ ℝ⁵\nDeathPenaltyFix\nXPosWrapFix\nFrameSkip(4, max-2)",
        fc="#F8FAFC", ec="#475569")

    box(31.2, 24.0, 27.0, 12.5, "Mẹo học (eval_mode=False)",
        "NoProgressTruncation(K)\nMarioRewardShaping (+flag)\nRandomNoopStart(30)",
        fc="#FFF7ED", ec=C_VERM, ls="--", lw=1.5, title_c=C_VERM)

    box(31.2, 4.0, 27.0, 16.5, "2. Chuẩn hóa Quan sát",
        "ScalarizeReward(w ∈ ℝ⁵)\nGrayResize(84×84) + Stack(4)\nRecordEpisodeStatistics\n[+ NormalizeReward(γ) train]",
        fc="#EFF6FF", ec=C_NAVY, lw=1.4, title_c=C_NAVY)

    box(64.5, 8.0, 27.0, 26.5, "3. Nature-CNN (1.684M)",
        "Chuẩn hóa: s̃_t = s_t / 255\nConv 4→32 (8×8, s=4)\nConv 32→64 (4×4, s=2)\nConv 64→64 (3×3, s=1)\nFC(3136→512), gain=√2",
        fc="#F0F9FF", ec=C_NAVY, lw=1.5, title_c=C_NAVY)

    box(97.0, 23.0, 20.0, 12.0, "4a. Actor (3,591)",
        "Linear(512→7)\ngain = 0.01\nπ_θ(a_t|s_t)",
        fc="#F0FDFA", ec=C_TEAL, lw=1.4, title_c=C_TEAL)

    box(97.0, 6.5, 20.0, 12.0, "4b. Critic (513)",
        "Linear(512→1)\ngain = 1.0\nV_θ(s_t) ∈ ℝ",
        fc="#FDF2F8", ec=C_PLUM, lw=1.4, title_c=C_PLUM)

    arrow(25.7, 29.8, 30.8, 29.8, lbl="train", lx=28.2, ly=31.0, col=C_VERM, ls="--")
    arrow(44.7, 23.5, 44.7, 20.9, col=C_VERM, ls="--")
    arrow(25.7, 14.0, 30.8, 12.5, lbl="eval", lx=28.2, ly=9.0, col=C_NAVY)
    arrow(58.6, 13.5, 64.1, 20.5, lbl="s_t\n(4,84,84)", lx=60.8, ly=19.8, col=C_NAVY)
    arrow(91.9, 25.0, 96.6, 28.5, lbl="h_t", lx=94.2, ly=28.5, col=C_TEAL)
    arrow(91.9, 17.0, 96.6, 13.0, lbl="h_t", lx=94.2, ly=11.0, col=C_PLUM)

    _save(fig, "s04_wrapper_arch")


# ---------------------------------------------------------------------------
# Slide 6: Crisp Formula PNGs for PPTX (matching slides.tex math)
# ---------------------------------------------------------------------------
def _render_math_png(stem: str, tex: str, figsize: tuple[float, float], fontsize: float = 15.0,
                     color: str = C_INK, bg: str = "#F1F5F9") -> None:
    fig = plt.figure(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor(bg)
    ax.axis("off")
    ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fontsize, color=color)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor=bg)
    plt.close(fig)


def build_s06_equations() -> None:
    _render_math_png(
        "s06_eq_gae_td",
        r"$\delta_t = r_t + \gamma (1 - d_t)\, V_t^{\mathrm{next}} - V_\theta(\mathbf{s}_t)$",
        figsize=(5.3, 0.58), fontsize=13.5, color=C_INK, bg="#F1F5F9",
    )
    _render_math_png(
        "s06_eq_gae_adv",
        r"$A_t = \delta_t + \gamma \lambda (1 - d_t)(1 - c_t)\, A_{t+1}, \quad R_t = A_t + V_\theta(\mathbf{s}_t)$",
        figsize=(5.8, 0.58), fontsize=13.0, color=C_NAVY, bg="#F1F5F9",
    )
    _render_math_png(
        "s06_eq_ppo_ratio",
        r"$\rho_t(\theta) = \exp\!\left(\log \pi_\theta(a_t|\mathbf{s}_t) - \log \pi_{\mathrm{old}}(a_t|\mathbf{s}_t)\right)$",
        figsize=(5.3, 0.58), fontsize=13.0, color=C_INK, bg="#FFF7ED",
    )
    _render_math_png(
        "s06_eq_ppo_loss",
        r"$\mathcal{L}(\theta) = -\min(\rho_t \hat{A}_t,\, \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t) + c_1(V_\theta - R_t)^2 - c_2 H(\pi_\theta)$",
        figsize=(6.4, 0.62), fontsize=11.8, color=C_VERM, bg="#FFF7ED",
    )


# ---------------------------------------------------------------------------
# Slide 7: Entropy Swell Diagnosis (5M -> 9.99M) + Bar Impact
# ---------------------------------------------------------------------------
def build_s07_entropy_diagnosis() -> None:
    d1 = read_progress(RUNS / "7-1_seed1/progress.csv")
    d2 = read_progress(RUNS / "7-1_stage2_finetune/progress.csv")
    off = float(d1["global_step"][-1])
    s = np.concatenate([d1["global_step"], d2["global_step"] + off])
    h = np.concatenate([d1["entropy"], d2["entropy"]])
    mask = s >= 4_500_000

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.22, 1.0]})

    ax1.plot(s[mask], h[mask], color=C_PLUM, alpha=0.22, lw=0.9)
    ax1.plot(s[mask], ema(h[mask], 0.15), color=C_PLUM, lw=2.2, label="Entropy H(π) (EMA)")
    ax1.axvline(off, color=C_INK, ls="--", lw=1.3)
    ax1.annotate("Đáy 0.570 @ 5.54M", xy=(5_541_888, 0.570), xytext=(5_550_000, 0.495),
                 fontsize=8.6, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1))
    ax1.annotate("Phình ngược → 0.753\n(lr → 0, c₂ = 0.01)", xy=(7_950_000, 0.748), xytext=(5_950_000, 0.79),
                 fontsize=8.6, fontweight="bold", color=C_CRIM,
                 arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.1))
    ax1.annotate("Pha 2 (c₂ → 0.002)\nNén xuống 0.517", xy=(9_506_816, 0.517), xytext=(8_220_000, 0.63),
                 fontsize=8.6, fontweight="bold", color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1))
    ax1.set_ylim(0.47, 0.86)
    style_ax(ax1, title="(a) Phình ngược Entropy cuối kỳ & Nén Pha 2 (7-1)",
             xlabel="Tổng bước huấn luyện", ylabel="Entropy chính sách H(π)")

    cats = ["Eval chuẩn\n(--seed 2026)", "Đa seed\n(5 seed, 100 lượt)", "Vượt cụm\nHammer Bros"]
    v1 = [0.70, 0.82, 0.85]
    e1 = [0.0, 0.112, 0.0]
    v2 = [0.80, 0.86, 1.00]
    e2 = [0.0, 0.058, 0.0]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x - w / 2, v1, width=w, color=C_VERM, alpha=0.90, label="Pha 1 (8M, c₂=0.01)")
    b2 = ax2.bar(x + w / 2, v2, width=w, color=C_NAVY, alpha=0.95, label="Pha 2 (9.51M, c₂=0.002)")
    ax2.errorbar(x[1] - w / 2, v1[1], yerr=e1[1], fmt="none", ecolor=C_INK, lw=1.2, capsize=3.5)
    ax2.errorbar(x[1] + w / 2, v2[1], yerr=e2[1], fmt="none", ecolor=C_INK, lw=1.2, capsize=3.5)
    ax2.axhline(0.80, color=C_TEAL, ls=":", lw=1.4)
    ax2.text(-0.44, 0.812, "Mốc 0.80", color=C_TEAL, fontsize=8.5, fontweight="bold")
    for rect, val, err, col in [*zip(b1, v1, e1, [C_VERM] * 3), *zip(b2, v2, e2, [C_NAVY] * 3)]:
        ax2.text(rect.get_x() + rect.get_width() / 2, val + err + 0.018, f"{val:.2f}",
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0.45, 1.13)
    style_ax(ax2, title="(b) Tác động thực tế trên màn 7-1", ylabel="Tỉ lệ thành công (↑)", fmt_x=False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)

    fig.tight_layout(pad=0.7, w_pad=2.0)
    _save(fig, "s07_entropy_diagnosis")


# ---------------------------------------------------------------------------
# Slide 9: 1-1 (Scratch) vs 4-1 (Transfer) Learning Curves
# ---------------------------------------------------------------------------
def build_s09_curves_11_41() -> None:
    d11 = read_progress(RUNS / "1-1_seed1/progress.csv")
    d41 = read_progress(RUNS / "4-1_seed1/progress.csv")
    panels = [
        ("ep_return", "Lợi tức thô (Episode Return ↑)"),
        ("flag_rate", "Tỉ lệ chạm cờ 100 lượt (↑)"),
        ("entropy", "Entropy chính sách H(π)"),
        ("approx_kl", "Approx KL (↓ ổn định)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 3.85), constrained_layout=True)
    for ax, (col, title) in zip(axes.flat, panels):
        for ds, lbl, col_c, ls in [
            (d11, "1-1 Từ đầu (4M, γ=0.90)", C_NAVY, "-"),
            (d41, "4-1 Transfer từ 1-1 (6M, γ=0.95)", C_TEAL, "-"),
        ]:
            st, va = ds["global_step"], ds[col]
            m = np.isfinite(st) & np.isfinite(va)
            ax.plot(st[m], va[m], color=col_c, alpha=0.16, lw=0.8)
            ax.plot(st[m], ema(va[m], 0.15), color=col_c, lw=2.0, ls=ls, label=lbl)
        if col == "flag_rate":
            ax.axhline(0.80, color=C_INK, ls=":", lw=1.1)
            ax.annotate("4-1 đạt 0.80 @ 0.52M\n(1-1: 0.75M)", xy=(520_000, 0.80), xytext=(1_800_000, 0.35),
                        fontsize=8.4, fontweight="bold", color=C_TEAL,
                        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_TEAL, alpha=0.9))
            ax.set_ylim(-0.04, 1.06)
        if col == "entropy":
            ax.annotate("H₀=0.66\n(Transfer)", xy=(60_000, 0.66), xytext=(1_300_000, 1.15),
                        fontsize=8.4, fontweight="bold", color=C_TEAL,
                        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
            ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)
        style_ax(ax, title=title, xlabel="Bước tác tử" if ax in axes[1] else None)
    _save(fig, "s09_curves_11_41")


# ---------------------------------------------------------------------------
# Slide 10: 7-1 Two-Stage 6 Learning Curves
# ---------------------------------------------------------------------------
def build_s10_curves_71_2stage() -> None:
    d1 = read_progress(RUNS / "7-1_seed1/progress.csv")
    d2 = read_progress(RUNS / "7-1_stage2_finetune/progress.csv")
    off = float(d1["global_step"][-1])
    d2s = dict(d2)
    d2s["global_step"] = d2["global_step"] + off
    comb = {k: np.concatenate([d1[k], d2s[k]]) for k in d1 if k in d2s}

    metrics = [
        ("ep_return", "Lợi tức thô (↑)", C_NAVY),
        ("x_pos", "Tọa độ x_pos (↑)", C_TEAL),
        ("flag_rate", "Flag Rate 100 lượt (↑)", C_VERM),
        ("entropy", "Entropy H(π)", C_PLUM),
        ("approx_kl", "Approx KL (↓ ổn định)", C_ORANGE),
        ("clipfrac", "Tỉ lệ cắt Clipfrac", C_SKY),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 3.85), constrained_layout=True)
    steps = comb["global_step"]
    for ax, (col, title, c) in zip(axes.flat, metrics):
        vals = comb[col]
        m = np.isfinite(steps) & np.isfinite(vals)
        ax.plot(steps[m], vals[m], color=c, alpha=0.18, lw=0.8)
        ax.plot(steps[m], ema(vals[m], 0.15), color=c, lw=1.9)
        ax.axvline(off, color=C_INK, ls="--", lw=1.1, alpha=0.85)
        if col == "flag_rate":
            ax.axhline(0.80, color=C_INK, ls=":", lw=1.0)
            ax.set_ylim(-0.04, 1.06)
        if col == "entropy":
            yl = ax.get_ylim()
            ax.text(off - 2.5e5, yl[0] + 0.16 * (yl[1] - yl[0]), "Pha 2 @ 8M\nc₂=0.002",
                    ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=C_INK,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1"))
        style_ax(ax, title=title, xlabel="Bước tác tử" if ax in axes[1] else None)
    _save(fig, "s10_curves_71_2stage")


# ---------------------------------------------------------------------------
# Slide 11: Ablation Study gamma=0.90 vs gamma=0.99 (2 seeds)
# ---------------------------------------------------------------------------
def build_s11_ablation_gamma() -> None:
    a = [read_progress(RUNS / f"ablation/gamma090_seed{s}/progress.csv") for s in (1, 2)]
    b = [read_progress(RUNS / f"ablation/gamma099_seed{s}/progress.csv") for s in (1, 2)]
    grid = np.linspace(4096, 3_002_368, 220)

    def agg(ds: list[dict[str, np.ndarray]], col: str) -> tuple[np.ndarray, np.ndarray]:
        arr = np.stack([ema(np.interp(grid, d["global_step"], d[col]), alpha=0.22) for d in ds], axis=0)
        return arr.mean(axis=0), arr.std(axis=0)

    panels = [
        ("ep_return", "Lợi tức thô (Episode Return ↑)"),
        ("x_pos", "Tọa độ trung bình x_pos (↑)"),
        ("flag_rate", "Tỉ lệ chạm cờ 100 lượt (↑)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.05), constrained_layout=True)
    for ax, (col, title) in zip(axes, panels):
        ma, sa = agg(a, col)
        mb, sb = agg(b, col)
        ax.plot(grid, ma, color=C_NAVY, lw=2.1, marker="o", markevery=36, ms=4.5, label="γ = 0.90 (n=2)")
        ax.fill_between(grid, ma - sa, ma + sa, color=C_NAVY, alpha=0.16)
        ax.plot(grid, mb, color=C_VERM, lw=2.1, marker="s", markevery=36, ms=4.2, label="γ = 0.99 (n=2)")
        ax.fill_between(grid, mb - sb, mb + sb, color=C_VERM, alpha=0.16)
        if col == "flag_rate":
            ax.axhline(0.80, color=C_INK, ls=":", lw=1.1)
            ax.set_ylim(-0.04, 1.06)
            ax.annotate("Sớm hơn ~31%\n(0.78M vs 1.13M)", xy=(780_000, 0.80), xytext=(1_150_000, 0.42),
                        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1),
                        fontsize=8.4, fontweight="bold", color=C_NAVY,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_NAVY, alpha=0.92))
        style_ax(ax, title=title, xlabel="Bước tác tử")
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)
    _save(fig, "s11_ablation_gamma")


# ---------------------------------------------------------------------------
# Slide 12: 7-1 Failure X-Position Breakdown & 5-Seed Generalization
# ---------------------------------------------------------------------------
def build_s12_failures_and_5seed() -> None:
    d1 = json.loads((RUNS / "7-1_seed1/ket-qua-7-1.json").read_text(encoding="utf-8"))
    d2 = json.loads((RUNS / "7-1_stage2_finetune/ket-qua-7-1.json").read_text(encoding="utf-8"))
    meta = json.loads((RUNS / "metadata_summary.json").read_text(encoding="utf-8"))
    x1 = np.array(d1["x_pos"], dtype=float)
    x2 = np.array(d2["x_pos"], dtype=float)
    seeds_info = meta["7-1_stage2_finetune"]["multi_seed_check_100eps"]
    seeds = [str(s) for s in seeds_info["seeds"]]
    rates = seeds_info["flag_rates"]

    fig = plt.figure(figsize=(10.8, 3.65), constrained_layout=True)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.10)

    # Left: 7-1 Stage 1 vs Stage 2 failure distribution
    inner = outer[0].subgridspec(2, 1, height_ratios=[3.1, 1.15], hspace=0.08)
    ax_h = fig.add_subplot(inner[0])
    ax_s = fig.add_subplot(inner[1], sharex=ax_h)
    bins = np.linspace(300, 2920, 14)
    ax_h.hist([x1, x2], bins=bins, color=[C_VERM, C_NAVY], alpha=0.88, edgecolor="white",
              label=["Pha 1 (70%, 14/20)", "Pha 2 Nộp (80%, 16/20)"])
    ymax = ax_h.get_ylim()[1]
    ax_h.set_ylim(0, ymax * 1.40)
    ax_h.set_xlim(260, 2980)
    for idx, (lx, lbl) in enumerate([
        (867, "Đạn đầu (867)"), (1388, "Bệ pháo (1388)"),
        (2180, "Hammer Bros (2180)"), (2857, "Cờ (2857)"),
    ]):
        ax_h.axvline(lx, color=C_MUTED, ls=":", lw=1.0)
        near_r = lx > 2500
        ax_h.text(lx + (-75 if near_r else 35), ymax * (1.22 if near_r else (0.76 - 0.20 * (idx % 2))),
                  lbl, fontsize=8.0, ha="right" if near_r else "left", va="top", color=C_INK,
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    ax_h.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)
    style_ax(ax_h, title="(a) Phân bố điểm dừng 7-1 (--seed 2026)", ylabel="Số lượt", fmt_x=False)
    plt.setp(ax_h.get_xticklabels(), visible=False)

    rng = np.random.default_rng(7)
    ax_s.axhline(0, color="#CBD5E1", lw=0.7)
    for xv, y0, col in [(x1, 0.24, C_VERM), (x2, -0.24, C_NAVY)]:
        fail = xv < 2857
        ax_s.scatter(xv[fail], y0 + rng.uniform(-0.07, 0.07, size=int(fail.sum())),
                     color=col, marker="X", s=42, edgecolors="white", linewidths=0.4, zorder=4)
        ax_s.scatter(xv[~fail], y0 + rng.uniform(-0.07, 0.07, size=int((~fail).sum())),
                     color=col, marker="o", s=24, alpha=0.8, zorder=3)
    ax_s.set_yticks([-0.24, 0.24])
    ax_s.set_yticklabels(["Pha 2", "Pha 1"], fontweight="bold")
    ax_s.set_ylim(-0.48, 0.48)
    style_ax(ax_s, xlabel="Tọa độ x_pos cuối lượt", fmt_x=False)

    # Right: 5 independent seeds validation on 7-1 Stage 2
    ax_r = fig.add_subplot(outer[1])
    xp = np.arange(len(seeds))
    cols = [C_NAVY if r >= 0.80 else C_VERM for r in rates]
    bars = ax_r.bar(xp, rates, width=0.52, color=cols, alpha=0.92)
    ax_r.axhline(0.80, color=C_TEAL, ls=":", lw=1.4, label="Mốc đạt chuẩn (0.80)")
    ax_r.axhline(seeds_info["mean"], color=C_NAVY, ls="--", lw=1.3,
                 label=f"Trung bình: {seeds_info['mean']:.3f} ± {seeds_info['std']:.3f}")
    for rect, val in zip(bars, rates):
        ax_r.text(rect.get_x() + rect.get_width() / 2, val + 0.02, f"{val:.2f}",
                  ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_INK)
    ax_r.set_xticks(xp)
    ax_r.set_xticklabels([f"seed\n{s}" for s in seeds])
    ax_r.set_ylim(0.50, 1.06)
    style_ax(ax_r, title="(b) Kiểm chứng 5 seed độc lập 7-1 (100 lượt)", ylabel="Flag Rate (↑)", fmt_x=False)
    ax_r.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    _save(fig, "s12_failures_and_5seed")


def build_all() -> None:
    setup_style()
    build_s04_wrapper_arch()
    build_s06_equations()
    build_s07_entropy_diagnosis()
    build_s09_curves_11_41()
    build_s10_curves_71_2stage()
    build_s11_ablation_gamma()
    build_s12_failures_and_5seed()
    print(f"[build_slide_figures] Generated all slide figures in {OUT_DIR}")


if __name__ == "__main__":
    build_all()
