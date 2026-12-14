"""Run from the repository root with python -m stretch.hard_mining."""
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

from lib.model import train_detector_head
from run import MAX_DAY_DROP
from stretch.common import dataset, pool, split, sweep


def main():
    pack = dataset()
    sx, sy = pool(pack)
    x, y, *_ = split(pack)
    uncertainty_distance = np.abs(train_detector_head(x, y).predict_proba(sx) - 0.5)
    k = len(sy) // 2
    hard = np.argsort(uncertainty_distance, kind="stable")[:k]
    random = np.random.default_rng(27).choice(len(sy), size=k, replace=False)
    fig = Figure(figsize=(10, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    for name, ids in (("random", random), ("hard", hard)):
        rows, alpha, cal = sweep(pack, sx[ids], sy[ids])
        label, color, marker = (("Ngẫu nhiên", "#16628c", "o") if name == "random"
                                else ("Mẫu khó", "#b34b19", "s"))
        for ax, key in zip(axes, ("night_rain_recall", "day_clear_f1")):
            ax.plot([r["alpha"] for r in rows], [r[key] for r in rows],
                    label=label, color=color, marker=marker, linewidth=2)
        print(name, k, uncertainty_distance[ids].mean(), alpha, cal)
        for row in rows:
            print("%.2f %.4f %.4f %.4f" % (row["alpha"], row["night_rain_recall"],
                                           row["day_clear_f1"], row["day_clear_recall"]))

    axes[1].axhline(rows[0]["day_clear_f1"] - MAX_DAY_DROP, color="#655974",
                    linestyle="--", label="Sàn F1 ban ngày")
    for ax, title in zip(axes, ("Recall đêm mưa", "F1 ban ngày")):
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel("Tỷ trọng dữ liệu tổng hợp (α)")
        ax.set_xticks([r["alpha"] for r in rows])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="lower left" if ax is axes[1] else "lower right")
    fig.savefig(Path(__file__).with_name("comparison.png"), dpi=155)


if __name__ == "__main__":
    main()
