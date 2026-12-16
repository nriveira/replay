"""Figures for replay-tune: how much each plugin parameter is worth around the optimum, and the optimum
against the start, named configurations and candidate movement gates.

usage: python tools/plot_tune.py <out_dir> <tune folder> [<tune folder> ...]

Each tune folder is one replay-tune result (profile.csv, compare.csv, meta.json). Writes
tune_profile_<rate>.png per folder and tune_compare.png for all of them side by side.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TXT, TX2, GRID, BLUE, REF, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#666666", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "xtick.color": TX2, "ytick.color": TX2,
                     "text.color": TXT, "axes.labelcolor": TXT})
LABEL = {"detect_method": "Detect method", "ripple_std_off": "Offset Std Dev", "time_thresh": "Time Thresh. (ms)",
         "refr_time": "Refrac. Time (ms)", "rms_samples": "RMS Samples", "smooth_ms": "Smoothing (ms)",
         "hilbert_ms": "Hilbert Win. (ms)", "max_dur": "Max Duration (ms)", "baseline": "Baseline",
         "adapt_tau": "Adapt Tau (s)", "filter": "Filter", "filt_lo": "Filt. Low (Hz)", "filt_hi": "Filt. High (Hz)",
         "filt_order": "Filt. Order", "notch_hz": "Notch Hz", "mov_detect": "Mov. Detect", "acc_thresh": "Acc. Thresh. (m/s²)",
         "acc_window": "Acc. Window (ms)", "mov_std": "Mov. Std Dev", "min_time_st": "Min Time Steady (ms)",
         "min_time_mov": "Min Move Time (ms)", "noise_std": "Noise Std Dev", "noise_mode": "Noise Use", "calib_on": "Calibrate on"}


def _style(ax):
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def profile(folder: Path, out: Path) -> None:
    P = pd.read_csv(folder / "profile.csv", keep_default_na=False)
    C = pd.read_csv(folder / "compare.csv", keep_default_na=False)
    meta = json.loads((folder / "meta.json").read_text())
    start = C[C.name == "start"].iloc[0]
    opt = C[C.name == "optimum"].iloc[0]
    params = list(dict.fromkeys(P.param))
    ncol = 5
    nrow = int(np.ceil(len(params) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.9 * nrow + 1.2), sharey=True, squeeze=False)
    for ax in axes.flat[len(params):]:
        ax.axis("off")
    for ax, name in zip(axes.flat, params):
        d = P[P.param == name].reset_index(drop=True)
        x = np.arange(len(d))
        y = 100 * d.at_recall.astype(float)
        ax.plot(x, y, color=BLUE, lw=1.5, alpha=0.5, zorder=2)
        for i, r in d.iterrows():
            inr = str(r.at_in_range) == "True"
            chosen = str(r.chosen) == "True"
            ax.scatter([i], [100 * float(r.at_recall)], s=70 if chosen else 34, zorder=3,
                       facecolor=(ORANGE if chosen else BLUE) if inr else "white",
                       edgecolor="white" if inr else (ORANGE if chosen else BLUE), linewidth=1.5 if inr else 2)
        for i, r in d.iterrows():
            if r.get("tuned_with", ""):
                ax.annotate(r.tuned_with.replace(", ", "\n").replace("_", " "), (i, 100 * float(r.at_recall)),
                            xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=6.8, color=TX2)
        ax.axhline(100 * start.recall, color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([v if len(v) < 10 else v.replace("/", "/\n") for v in d.value], fontsize=8,
                           rotation=0 if len(d) < 6 else 30)
        k = int(np.flatnonzero(d.chosen.astype(str) == "True")[0]) if (d.chosen.astype(str) == "True").any() else None
        lat = f", {float(d.at_latency_start_ms_median[k]):.1f} ms" if k is not None else ""
        ax.set_title(f"{LABEL.get(name, name)}", loc="left", fontsize=10, pad=16)
        if k is not None:
            ax.text(0.0, 1.02, f"best {d.value[k]}{lat}", transform=ax.transAxes, fontsize=8.5, color=TX2, va="bottom")
        _style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Recall (%)")
    rate = meta["rate_per_min"]
    h = [Line2D([], [], marker="o", ls="", ms=9, color=ORANGE, mec="white", label="the optimum's value"),
         Line2D([], [], marker="o", ls="", ms=7, color=BLUE, mec="white", label="one change from the optimum"),
         Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec=BLUE, mew=2, label="cannot reach the rate (read at the nearest threshold)"),
         Line2D([], [], color=REF, lw=1, ls=(0, (3, 3)), label=f"start (as run): {100 * start.recall:.0f}%")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"Each plugin parameter around the optimum, at {rate:g} false-or-unreviewed triggers / min",
                 x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 1 - 0.62 / fig.get_figheight(),
             f"{meta['n_labelled_yes']} hand-labelled ripples scored. Optimum: recall {100 * opt.recall:.0f}% "
             f"(start {100 * start.recall:.0f}%), precision {100 * float(opt.precision_reviewed):.0f}%, median latency "
             f"{float(opt.latency_ms):.1f} ms, at Onset Std Dev {float(opt.onset_sd):.2f}. Onset Std Dev is solved for the rate in every point.",
             fontsize=9, color=TX2)
    fig.tight_layout(rect=(0, 0.35 / fig.get_figheight(), 1, 1 - 0.85 / fig.get_figheight()))
    fig.savefig(out / f"tune_profile_{rate:g}.png", dpi=200)
    plt.close(fig)


def compare(folders: list[Path], out: Path) -> None:
    nrows = max(len(pd.read_csv(f / "compare.csv")) for f in folders)
    fig, axes = plt.subplots(1, 2 * len(folders), figsize=(6.6 * len(folders) + 2.5, 0.5 * nrows + 2.6), squeeze=False)
    axes = axes[0]
    for j, folder in enumerate(folders):
        C = pd.read_csv(folder / "compare.csv", keep_default_na=False)
        meta = json.loads((folder / "meta.json").read_text())
        C = C.iloc[::-1].reset_index(drop=True)
        for m, (col, title) in enumerate((("recall", "Recall (%)"), ("precision_reviewed", "Precision on reviewed (%)"))):
            ax = axes[2 * j + m]
            d = "d_recall" if col == "recall" else "d_precision"
            base = 100 * float(C[C.name == "start"].iloc[0][col])
            for i, r in C.iterrows():
                c = REF if r["name"] == "start" else ORANGE if r["name"] == "optimum" else BLUE
                inr = str(r.rate_in_range) == "True"
                lo, hi = (min(100.0, max(0.0, base + 100 * float(r[d + q]))) for q in ("_ci_lo", "_ci_hi"))
                ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
                ax.scatter([100 * float(r[col])], [i], s=64, zorder=3, facecolor=c if inr else "white",
                           edgecolor="white" if inr else c, linewidth=2)
                if m == 1:
                    ax.text(1.02, i, f"{float(r.latency_ms):.1f} ms" if np.isfinite(float(r.latency_ms)) else "no triggers", transform=ax.get_yaxis_transform(), va="center",
                            fontsize=8.5, color=TX2)
            ax.axvline(base, color=REF, lw=1, ls=(0, (3, 3)), zorder=1)
            ax.set_yticks(range(len(C)))
            ax.set_yticklabels([n.replace("plugin_", "plugin ").replace("_", " ") for n in C.name] if m == 0 and j == 0 else [],
                               fontsize=9)
            ax.set_ylim(-0.6, len(C) - 0.4)
            ax.grid(axis="x", color=GRID)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{title}\nat {meta['rate_per_min']:g} triggers / min", loc="left", fontsize=10)
    h = [Line2D([], [], marker="o", ls="", ms=8, color=ORANGE, mec="white", label="the plugin optimum"),
         Line2D([], [], marker="o", ls="", ms=8, color=BLUE, mec="white", label="other configuration, or optimum + a candidate gate"),
         Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=BLUE, mew=2, label="cannot reach the rate"),
         Line2D([], [], color=BLUE, lw=2, label="95% interval of the change from the start (paired 60 s blocks)")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("The plugin optimum against the start, the plugin's defaults and candidate movement gates "
                 "(median latency at right)", x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout(rect=(0, 1.0 / fig.get_figheight(), 0.97, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(out / "tune_compare.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    folders = [Path(f) for f in sys.argv[2:]]
    for f in folders:
        profile(f, out)
    compare(folders, out)
