"""Slide-ready comparison on the shared strict-swap confirmation graphs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results")


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text()).values()


def main():
    models = {
        "Raw-graph GNN": [
            [r[n]["both"] for r in read("rigidity_pebble_gnn_raw")]
            for n in ("32", "48")
        ],
        "Frozen RSP-Net": [
            [
                round(24 * r["pair"]["test"][f"swap_{n}"]["both"])
                for r in read("rigidity_rsp_frozen_mix")
            ]
            for n in ("32", "48")
        ],
        "Frozen MPNN": [
            [
                round(24 * r["mpnn"]["test"][f"swap_{n}"]["both"])
                for r in read("rigidity_rsp_frozen_mix")
            ]
            for n in ("32", "48")
        ],
        "Frozen score blend": [
            [
                round(24 * r["additive"]["test"][f"swap_{n}"]["both"])
                for r in read("rigidity_rsp_frozen_mix")
            ]
            for n in ("32", "48")
        ],
        "GNN reads pebble state": [
            [round(24 * r[n]["neural_head_both"]) for r in read("rigidity_pebble_gnn")]
            for n in ("32", "48")
        ],
        "GNN learns pebble search": [
            [r[n]["both"] for r in read("rigidity_pebble_decode_audit")]
            for n in ("32", "48")
        ],
    }
    controls = json.loads((ROOT / "rigidity_pebble_pair_controls.json").read_text())
    pair_models = {
        label: [[r[n] for r in controls[name].values()] for n in ("32", "48")]
        for name, label in (
            ("pairstate_circ", "Original pair-state"),
            ("e6F_pairstate", "Padded pair-state F"),
        )
    }
    models = {**pair_models, **models}
    fig, (ax, flow) = plt.subplots(
        1, 2, figsize=(14, 7.875), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    fig.patch.set_facecolor("#f7f8fc")
    for panel in (ax, flow):
        panel.set_facecolor("#f7f8fc")
    fig.text(
        0.055,
        0.91,
        "Learning the search changes the outcome",
        fontsize=29,
        weight="bold",
        color="#18233c",
    )
    fig.text(
        0.055,
        0.86,
        "Strict matched graphs · both the intact and broken cases must be classified correctly",
        fontsize=13,
        color="#40516d",
    )
    fig.subplots_adjust(left=0.225, right=0.965, top=0.75, bottom=0.19, wspace=0.27)
    y = np.arange(len(models))[::-1]
    for i, (size, color) in enumerate(
        (("32 joints", "#8099cc"), ("48 joints", "#087f75"))
    ):
        vals = [v[i] for v in models.values()]
        pos = y + (0.16 if i == 0 else -0.16)
        mean = [np.mean(v) for v in vals]
        ax.barh(pos, mean, height=0.26, color=color, label=size, alpha=0.9)
        for j, v in enumerate(vals):
            ax.scatter(v, [pos[j]] * len(v), color="#162445", s=15, zorder=3)
            ax.text(
                max(max(v), mean[j]) + 0.55,
                pos[j],
                f"{mean[j]:g}",
                va="center",
                fontsize=9,
                color="#18233c",
            )
    ax.set_yticks(y, list(models), fontsize=11)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlim(-0.5, 26.5)
    ax.set_xlabel("Pairs fully correct out of 24", fontsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.14), ncol=2, frameon=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    flow.axis("off")
    for y0, title, detail, color in (
        (
            0.88,
            "Learned message passing",
            "Predict reachable joints at each round.",
            "#087f75",
        ),
        (
            0.59,
            "Single-path decoder",
            "Follow one predicted path. Check its moves.",
            "#405a91",
        ),
        (
            0.30,
            "Explicit pebble rules",
            "Update counts and apply the four-pebble test.",
            "#405a91",
        ),
    ):
        flow.text(
            0.03,
            y0,
            title,
            weight="bold",
            fontsize=15,
            color=color,
            transform=flow.transAxes,
        )
        flow.text(
            0.03,
            y0 - 0.085,
            detail,
            fontsize=10.6,
            color="#40516d",
            transform=flow.transAxes,
        )
        if y0 > 0.4:
            flow.text(
                0.06, y0 - 0.19, "↓", fontsize=20, color=color, transform=flow.transAxes
            )
    flow.text(
        0.03,
        0.04,
        "All-open search control: 0 of 24 at 48 joints",
        fontsize=10.2,
        weight="bold",
        color="#18233c",
        transform=flow.transAxes,
    )
    fig.text(
        0.055,
        0.078,
        "Bars show seed means. Dots show individual seeds. All models use the same strict test graphs.",
        fontsize=10,
        color="#40516d",
    )
    fig.text(
        0.055,
        0.046,
        "Seed counts and training protocols differ. Exact search fallback is disabled in the learned-search arm.",
        fontsize=9.4,
        color="#40516d",
    )
    for extension in ("png", "pdf"):
        fig.savefig(
            f"presentation_package/Visuals/pebble_gnn_strict_comparison.{extension}",
            dpi=320,
        )


if __name__ == "__main__":
    main()
