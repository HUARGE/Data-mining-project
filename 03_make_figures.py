"""
Step 3 - Create the figures for the IEEE report.

Needs: results.csv (from 02_evaluate.py) and interactions.csv (from 01_prepare_data.py)
Run:   python 03_make_figures.py
Output (folder figures/, 300 dpi PNG, sized for an IEEE single/double column):
    performance_comparison.png   Precision@5 / Recall@5 / MAP@5: content-based vs baselines
    rating_distribution.png      how many ratings of 1..5 are in the final dataset
    pipeline.png                 recommendation pipeline (methodology)
    architecture.png             software architecture: scripts, data files, GUI

The GUI screenshot is NOT generated here: take it from the running app.
"""
import os

import matplotlib
matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

OUT_DIR = "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})


def performance_comparison():
    res = pd.read_csv("results.csv", index_col=0)
    metrics = [c for c in res.columns if c not in ("users_evaluated", "Coverage")]
    models = list(res.index)
    colors = ["#1f4e79", "#e08a2c", "#a6a6a6"]
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, model in enumerate(models):
        xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(metrics))]
        vals = [res.loc[model, m] for m in metrics]
        bars = ax.bar(xs, vals, width, label=model, color=colors[i % len(colors)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"{v:.4f}",
                    ha="center", va="bottom", fontsize=5, rotation=90)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics)
    ax.set_yscale("log")  # random baseline is ~50x smaller: log scale keeps it visible
    ax.set_ylim(top=ax.get_ylim()[1] * 12)
    ax.set_ylabel("Score (log scale)")
    ax.legend(fontsize=6, loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/performance_comparison.png", dpi=300)
    plt.close(fig)


def rating_distribution():
    inter = pd.read_csv("interactions.csv")
    counts = inter.rating.round().astype(int).value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#1f4e79")
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}", ha="center",
                va="bottom", fontsize=6)
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of interactions")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/rating_distribution.png", dpi=300)
    plt.close(fig)


def pipeline():
    steps = [
        ("Raw data\nAmazon Reviews 2023\n(reviews + metadata)", "#d9e2f3"),
        ("Preprocessing\nuser sampling, duplicates,\n5-core, text cleaning", "#d9e2f3"),
        ("Train / test split\nper user, oldest 80% /\nnewest 20%", "#d9e2f3"),
        ("TF-IDF vectorization\n(fitted on train items)", "#fce4d6"),
        ("User profile\nrating-weighted mean of\nliked item vectors", "#fce4d6"),
        ("Cosine similarity\nprofile vs. all items", "#fce4d6"),
        ("Ranking\nexclude seen items,\ntop-5", "#e2efda"),
        ("Evaluation & GUI\nP@5, Recall@5, MAP@5\nStreamlit app", "#e2efda"),
    ]
    per_row, bw, bh, gap = 4, 1.6, 0.9, 0.35
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, per_row * (bw + gap) - gap + 0.2)
    ax.set_ylim(0, 2 * bh + 0.9)
    ax.axis("off")

    centers = []
    for k, (label, color) in enumerate(steps):
        row, col = divmod(k, per_row)
        x = 0.1 + col * (bw + gap)
        y = (1 - row) * (bh + 0.6) + 0.1
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.03",
                                    fc=color, ec="#404040", lw=0.7))
        ax.text(x + bw / 2, y + bh / 2, label, ha="center", va="center", fontsize=6.5)
        centers.append((x, y))

    arrow = dict(arrowstyle="-|>", color="#404040", lw=0.8)
    for k in range(len(steps) - 1):
        (x1, y1), (x2, y2) = centers[k], centers[k + 1]
        if k % per_row != per_row - 1:  # same row: left -> right
            ax.annotate("", xy=(x2, y2 + bh / 2), xytext=(x1 + bw, y1 + bh / 2),
                        arrowprops=arrow)
        else:                          # end of row: elbow down to next row
            mid_y = y1 - 0.3
            ax.plot([x1 + bw / 2, x1 + bw / 2], [y1, mid_y], color="#404040", lw=0.8)
            ax.plot([x1 + bw / 2, x2 + bw / 2], [mid_y, mid_y], color="#404040", lw=0.8)
            ax.annotate("", xy=(x2 + bw / 2, y2 + bh), xytext=(x2 + bw / 2, mid_y),
                        arrowprops=arrow)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/pipeline.png", dpi=300)
    plt.close(fig)


def architecture():
    """Software view: which script reads/writes which file, and who uses recsys.py."""
    boxes = {  # name: (x, y, w, h, label, color)
        "raw":   (0.1, 2.0, 1.7, 0.8, "Raw Amazon files\nreviews + metadata\n(.jsonl.gz)", "#ededed"),
        "prep":  (2.3, 2.0, 1.7, 0.8, "01_prepare_data.py\nsampling, cleaning,\nk-core, metadata join", "#d9e2f3"),
        "data":  (4.5, 2.0, 1.7, 0.8, "interactions.csv\nitems.csv\npreprocessing_stats.json", "#ededed"),
        "core":  (4.5, 0.55, 1.7, 0.9, "recsys.py (shared)\nsplit, TF-IDF, profile,\ncosine, top-5, metrics", "#fce4d6"),
        "eval":  (2.3, 0.0, 1.7, 0.8, "02_evaluate.py\nresults.csv, ablation.csv\nsignificance.csv", "#e2efda"),
        "fig":   (0.1, 0.0, 1.7, 0.8, "03_make_figures.py\nreport figures", "#e2efda"),
        "stats": (2.3, 1.02, 1.7, 0.68, "04_report_stats.py\nreport_stats.json", "#e2efda"),
        "gui":   (6.8, 0.55, 1.7, 0.9, "app.py (Streamlit GUI)\nuser ID -> top-5\nitem -> similar items", "#e2efda"),
        "user":  (6.8, 2.0, 1.7, 0.8, "End user\n(web browser)", "#ededed"),
    }
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 8.6)
    ax.set_ylim(-0.1, 2.9)
    ax.axis("off")
    for x, y, w, h, label, color in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                                    fc=color, ec="#404040", lw=0.7))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=6.3)

    def side(name, where):
        x, y, w, h = boxes[name][:4]
        return {"l": (x, y + h / 2), "r": (x + w, y + h / 2),
                "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[where]

    arrow = dict(arrowstyle="-|>", color="#404040", lw=0.8)
    for a, sa, b, sb in [("raw", "r", "prep", "l"), ("prep", "r", "data", "l"),
                         ("data", "b", "core", "t"), ("core", "l", "eval", "r"),
                         ("eval", "l", "fig", "r"), ("core", "r", "gui", "l"),
                         ("core", "l", "stats", "r")]:
        ax.annotate("", xy=side(b, sb), xytext=side(a, sa), arrowprops=arrow)
    # user <-> GUI: request (user ID) down, top-5 list back up
    (ux, uy), (gx, gy) = side("user", "b"), side("gui", "t")
    ax.annotate("", xy=(gx - 0.3, gy), xytext=(ux - 0.3, uy), arrowprops=arrow)
    ax.annotate("", xy=(ux + 0.3, uy), xytext=(gx + 0.3, gy), arrowprops=arrow)
    ax.text(ux - 0.38, (uy + gy) / 2, "user ID", ha="right", va="center", fontsize=5.5)
    ax.text(ux + 0.38, (uy + gy) / 2, "top-5", ha="left", va="center", fontsize=5.5)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/architecture.png", dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    performance_comparison()
    rating_distribution()
    pipeline()
    architecture()
    print(f"Figures saved in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()