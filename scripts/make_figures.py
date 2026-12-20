"""README figures from artifacts/metrics.json."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animerec import paths

OUT = paths.DOCS / "img"
BLUE, LIGHT, GREY, INK = "#1f5fd6", "#9bb7ee", "#9aa3b2", "#14181f"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def models(m: dict) -> None:
    order = [("popularity", "Most popular"), ("content", "Content\n(tags)"), ("item_knn", "Item-KNN"),
             ("ease", "EASE"), ("ease_liked", "EASE on\nliked titles"), ("two_stage", "Two-stage\n(re-ranked)")]
    labels = [label for _, label in order]
    recall = [m["test"][k]["recall@20"] for k, _ in order]
    ndcg = [m["test"][k]["ndcg@20"] for k, _ in order]
    x = range(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    colors = [GREY] * 5 + [BLUE]
    bars = ax.bar([i - 0.2 for i in x], recall, 0.4, color=colors, label="Recall@20")
    ax.bar([i + 0.2 for i in x], ndcg, 0.4, color=[LIGHT if c == BLUE else "#c9ced8" for c in colors], label="NDCG@20")
    for b, v in zip(bars, recall):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, max(recall) * 1.2)
    ax.set_title(f"Held-out titles rated 8+ found in the top 20 ({m['data']['eval_users']:,} test users)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "models.png")
    plt.close(fig)


def activity(m: dict) -> None:
    b = m["by_activity"]
    names = list(b)
    labels = [f"{n}\n(median {b[n]['median_rated']} rated)" for n in names]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.bar([i - 0.2 for i in x], [b[n]["ease"] for n in names], 0.4, color=GREY, label="EASE alone")
    bars = ax.bar([i + 0.2 for i in x], [b[n]["two_stage"] for n in names], 0.4, color=BLUE, label="Two-stage")
    for bar, n in zip(bars, names):
        gain = b[n]["two_stage"] / b[n]["ease"] - 1
        ax.text(bar.get_x() + bar.get_width() / 2, b[n]["two_stage"] + 0.01, f"+{gain:.0%}", ha="center", fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Recall@20")
    ax.set_ylim(0, 0.75)
    ax.set_title("Where the re-ranker helps: users grouped by how many titles they have rated", loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "activity.png")
    plt.close(fig)


def importance(m: dict) -> None:
    imp = list(m["reranker"]["importance"].items())[:10][::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.barh([k for k, _ in imp], [v for _, v in imp], color=BLUE)
    ax.set_xlabel("Share of total gain")
    ax.set_title("Re-ranker: top 10 features", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "importance.png")
    plt.close(fig)


def cold_start(m: dict) -> None:
    c = m["cold_start"]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    vals = [c["random"]["recall@10"], c["content"]["recall@10"]]
    bars = ax.bar(["Random", "Content\nmodel"], vals, color=[GREY, BLUE], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("Recall@10")
    ax.set_title(f"Cold start: {m['data']['cold_titles']} titles\nwith zero training ratings", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "cold_start.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = json.loads((paths.ARTIFACTS / "metrics.json").read_text())
    models(m)
    activity(m)
    importance(m)
    cold_start(m)
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
