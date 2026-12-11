"""Draw the learned-search model on the original eight-axis scorecard."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path("results")
    data = json.loads((root / "rigidity_pebble_scorecard.json").read_text())
    old = json.loads((root / "model_card_metrics.json").read_text())
    axes = {
        "familiar": "Familiar graphs",
        "d4": "Same graph\nTwo questions",
        "d4l": "Larger same graph",
        "v2": "Deep circuits",
        "clutter": "Ignores clutter",
        "long_red": "Long proof\nIntact",
        "long_ind": "Long proof\nBroken",
        "truss": "Matched trusses",
    }
    series = {
        "Learned pebble search": {
            k: np.mean([v[k] for v in data.values()]) for k in axes
        },
        "Original pair-state": old["pair-state (A')"],
        "Padded pair-state F": old["pair-state + padding (F)"],
        "MPNN": old["MPNN (exp3C)"],
    }
    fig = plt.figure(figsize=(14, 7.875), facecolor="#f7f8fc")
    ax = fig.add_axes(
        (0.065, 0.15, 0.51, 0.62), projection="polar", facecolor="#f7f8fc"
    )
    table = fig.add_axes((0.64, 0.18, 0.32, 0.56))
    table.axis("off")
    angle = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    for (label, values), color in zip(
        series.items(), ("#087f75", "#aa6652", "#765aa6", "#4b73ae"), strict=True
    ):
        vals = [100 * values[k] for k in axes]
        ax.plot(
            np.r_[angle, angle[0]],
            vals + vals[:1],
            label=label,
            color=color,
            lw=3 if label.startswith("Learned") else 1.7,
        )
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angle, axes.values(), fontsize=10)
    ax.tick_params(pad=12)
    ax.set_ylim(0, 102)
    ax.set_yticks([25, 50, 75, 100], ["25", "50", "75", "100"], fontsize=8)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.055,
        0.9,
        "Learned pebble search on the full scorecard",
        fontsize=26,
        weight="bold",
        color="#18233c",
    )
    fig.text(
        0.055,
        0.85,
        "Same eight tests as the original model cards",
        fontsize=12,
        color="#40516d",
    )
    table.text(
        0, 1.04, f"Learned search · {len(data)} seeds", fontsize=14, weight="bold"
    )
    for i, (k, label) in enumerate(axes.items()):
        val = series["Learned pebble search"][k]
        y = 0.92 - i * 0.12
        table.text(0, y, label.replace("\n", " "), fontsize=11)
        table.text(
            0.99,
            y,
            f"{val:.1%}",
            ha="right",
            fontsize=12,
            weight="bold",
            color="#087f75",
        )
    fig.text(
        0.055,
        0.045,
        "Clutter measures agreement before and after padding. Learned search uses explicit pebble updates and no exact search fallback.",
        fontsize=9.5,
        color="#40516d",
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            f"presentation_package/Visuals/pebble_gnn_full_circle.{ext}", dpi=320
        )


if __name__ == "__main__":
    main()
