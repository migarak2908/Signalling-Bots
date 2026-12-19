"""%run bots/compare.py 2col/n5/pair_fullinput 2col/n5/pair_plastic --out comparisons/compare.png

Add /g8000 to a folder to keep only its runs with 8000 generations, e.g. 3col/n6/pair_fullinput_plastic/g8000.

Top: held-out success on each seed's worse colour, one column per results folder.
Bottom: best training score over generations with the default scoring, so runs with --score or --worst-weight
compare fairly; one panel per folder, one line per seed."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bots.summarize import run_dirs

SOLVED = 0.9
SMOOTH = 50
BLUE = "#2a6fdb"


def worst_colour(folder: str) -> np.ndarray:
    runs = [json.loads((run / "results.json").read_text()) for run in run_dirs(folder)]
    return np.array([min(r["success"]) for r in runs])


def best_score(folder: str) -> np.ndarray:
    """Best default-mode score per generation. Older runs only have best fitness, which used the default scoring."""
    window = np.ones(SMOOTH) / SMOOTH
    histories = [np.load(run / "history.npz") for run in run_dirs(folder)]
    best = [h["best_plain"] if "best_plain" in h.files else h["best"] for h in histories]
    return np.stack([np.convolve(b, window, mode="valid") for b in best])


def plot_success(ax, folders: list[str]):
    rng = np.random.default_rng(0)
    for i, folder in enumerate(folders):
        success = worst_colour(folder)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(success)), success, s=40, color=BLUE, zorder=3)
        ax.text(i, 1.06, f"{(success >= SOLVED).sum()} / {len(success)}", ha="center")
    ax.axhline(SOLVED, color="grey", lw=1, ls="--", zorder=1)
    ax.set_xticks(range(len(folders)), folders, fontsize=8)
    ax.set_xlim(-0.5, len(folders) - 0.5)
    ax.set_ylim(-0.05, 1.12)
    ax.set_ylabel("success on the worse colour")
    ax.set_title("Held-out success per seed (top: seeds at least 90% on every colour)", fontsize=10)


def plot_fitness(ax, folder: str):
    best = best_score(folder)
    gens = np.arange(best.shape[1]) + SMOOTH
    for seed in best:
        ax.plot(gens, seed, color=BLUE, lw=0.8, alpha=0.35)
    ax.plot(gens, np.median(best, axis=0), color="black", lw=2)
    ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("generation")
    ax.set_title(folder, fontsize=8)


def main(folders: list[str], out: str):
    n = len(folders)
    fig, axes = plt.subplot_mosaic([["success"] * n, folders], figsize=(3.2 * n + 1, 7.5), height_ratios=[1, 0.9])
    plot_success(axes["success"], folders)
    for folder in folders:
        plot_fitness(axes[folder], folder)
    axes[folders[0]].set_ylabel(f"best training score, default scoring\n(seeds thin, median black, {SMOOTH}-gen mean)")
    for ax in axes.values():
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path("results", out), dpi=150)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--out", default="compare.png")
    args = parser.parse_args()
    main(args.folders, args.out)
