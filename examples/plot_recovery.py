"""Draw the two real observations used at an interleaved query on a registered path."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import FancyArrowPatch

from single_probe.geometry import frame
from single_probe.mechanics import von_mises
from single_probe.mesh import from_mesh
from single_probe.paths import QI, QUERIES, SI, SITES, STATES, stretch
from single_probe.recovery import line_weights, observation, recover

INK = "#172F43"
ACCENT = "#AC3B28"
MUTED = "#456174"


def figure(path, output):
    with np.load(path, allow_pickle=False) as data:
        xy, tri, v = data["xy"], data["tri"], data["vertices"]
        A = data["A"][:, :, :2]
    Q = frame(v)
    labels = np.arange(16) % 2
    Y = observation(A[SI], np.eye(2)[labels])
    query = 31
    weights = line_weights(SITES, labels, QUERIES, 2, "nearest")
    normal, tangent = weights[query].argmax(axis=-1)
    u = np.array([0.5, 0.5])
    estimate = recover(weights, Y)[query] @ u
    exact = A[QI[query]] @ u
    error = 100 * np.linalg.norm(estimate - exact) / np.linalg.norm(exact)
    print(f"Signed error for this query and load   {error:.4f}%")
    panels = [
        ("Tangential probe", "14 N/mm", SI[tangent], Y[tangent], np.array([0.0, 1.0])),
        ("Recovered response", "7 N/mm per axis", QI[query], estimate, u),
        ("Normal probe", "14 N/mm", SI[normal], Y[normal], np.array([1.0, 0.0])),
    ]
    stress = [von_mises(s.reshape(-1, 3)) for _, _, _, s, _ in panels]
    ceiling = np.ceil(max(z.max() for z in stress) / 20) * 20
    cmap = LinearSegmentedColormap.from_list(
        "stress",
        ["#152F53", "#235684", "#187F96", "#34AA9C", "#A7D393", "#F5DC84", "#F69B57", "#C83E36"],
    )
    norm = PowerNorm(gamma=0.62, vmin=0, vmax=ceiling)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig = plt.figure(figsize=(12.0, 4.65), facecolor="white")
    centers = (0.17, 0.5, 0.83)
    for k, (title, load, i, s, direction) in enumerate(panels):
        center = centers[k]
        ax = fig.add_axes([center - 0.157, 0.19, 0.314, 0.63])
        x, V = stretch(xy, v, STATES[i])
        origin = (V[0] + V[3]) * 0.5
        X = (x - origin) @ Q
        corners = (V - origin) @ Q
        c = from_mesh(x, tri, V)
        ax.tripcolor(X[:, 0], X[:, 1], tri, stress[k], shading="gouraud", cmap=cmap, norm=norm)
        boundary = c["edges"][c["counts"] == 1]
        ax.add_collection(LineCollection(X[boundary], colors=INK, linewidths=0.8, zorder=2))
        for j in np.linspace(0.05, 0.95, 13):
            a = (1 - j) * corners[0] + j * corners[3]
            ax.plot([a[0] - 5, a[0]], [a[1] - 4, a[1]], color=INK, lw=0.85)
        ax.plot(*corners[[0, 3]].T, color=INK, lw=2.8, solid_capstyle="round")
        for fraction in (0.18, 0.44, 0.70):
            pt = (1 - fraction) * corners[1] + fraction * corners[2]
            start = pt + np.array([6.0, 0.0])
            arrow = FancyArrowPatch(
                start,
                start + direction / np.linalg.norm(direction) * 23,
                mutation_scale=13,
                lw=1.65,
                arrowstyle="-|>",
                color=ACCENT,
                shrinkA=0,
                shrinkB=0,
            )
            ax.add_patch(arrow)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_xlim(-29, 195)
        ax.set_ylim(-117, 90)
        fig.text(
            center,
            0.925,
            title,
            ha="center",
            va="center",
            fontsize=16,
            color=ACCENT if k == 1 else INK,
            weight="bold",
        )
        fig.text(
            center,
            0.852,
            f"t = {STATES[i]:.3f}   /   {load}",
            color=MUTED,
            ha="center",
            fontsize=11,
        )
    for x0 in (0.335, 0.665):
        fig.add_artist(mpl.lines.Line2D([x0, x0], [0.22, 0.93], color="#D4DEE5", lw=0.75))
    cax = fig.add_axes([0.32, 0.112, 0.57, 0.028])
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(cmap=cmap, norm=norm),
        cax=cax,
        orientation="horizontal",
        ticks=np.linspace(0, ceiling, 6),
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=10.5, color=MUTED, labelcolor=MUTED, length=3)
    fig.text(
        0.286, 0.121, "von Mises stress (MPa)", fontsize=11.5, ha="right", va="center", color=INK
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    figure(args.path, args.output)
