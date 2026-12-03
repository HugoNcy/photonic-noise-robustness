"""Evaluation metrics and plots for phase 1."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data import BLOB_CENTERS, BLOB_STD, random_input_numbers, two_gaussian
from losses import DEFAULT_SIGMAS, mmd_loss


def noise_floor(
    n: int = 2048,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    repeats: int = 5,
    seed: int = 12345,
) -> float:
    """Average MMD between two independent samples of the target itself.

    A trained model cannot meaningfully go below this value: it is the MMD you get
    when the two samples come from exactly the same distribution.
    """
    values = []
    for r in range(repeats):
        a = two_gaussian(n, seed=seed + 2 * r)
        b = two_gaussian(n, seed=seed + 2 * r + 1)
        values.append(mmd_loss(a, b, sigmas=sigmas).item())
    return float(np.mean(values))


def reference_mmd(
    n: int = 2048,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    shift: float = 0.1,
    repeats: int = 5,
    seed: int = 54321,
) -> float:
    """MMD between the target and a deliberately wrong version of it: same blobs, but each
    center moved by `shift` toward the origin (10 % of the blob separation by default).

    This gives an interpretable scale for the test MMD of a model: below this value, the
    generated distribution is closer to the target than a distribution with a 10 % error
    on the blob positions.
    """
    values = []
    for r in range(repeats):
        g = torch.Generator().manual_seed(seed + r)
        a = torch.randn(n // 2, 2, generator=g) * BLOB_STD + BLOB_CENTERS[0] + torch.tensor([shift, 0.0])
        b = torch.randn(n - n // 2, 2, generator=g) * BLOB_STD + BLOB_CENTERS[1] - torch.tensor([shift, 0.0])
        wrong = torch.cat([a, b])
        values.append(mmd_loss(wrong, two_gaussian(n, seed=seed + 100 + r), sigmas=sigmas).item())
    return float(np.mean(values))


def blob_stats(points: torch.Tensor) -> dict[str, float]:
    """Assign each point to its nearest blob center and report, per blob, the fraction of
    points, the mean and the standard deviation. Expected: 0.5 / (+-1, 0) / 0.3."""
    pts = points.detach()
    dist = torch.cdist(pts, BLOB_CENTERS)  # (n, 2)
    label = dist.argmin(dim=1)
    stats: dict[str, float] = {}
    for k, name in enumerate(("left", "right")):
        sel = pts[label == k]
        stats[f"frac_{name}"] = float(sel.shape[0] / pts.shape[0])
        if sel.shape[0] > 1:
            stats[f"mean_x_{name}"] = float(sel[:, 0].mean())
            stats[f"mean_y_{name}"] = float(sel[:, 1].mean())
            stats[f"std_{name}"] = float(sel.std(dim=0).mean())  # average of std_x and std_y
        else:
            stats[f"mean_x_{name}"] = stats[f"mean_y_{name}"] = stats[f"std_{name}"] = float("nan")
    return stats


@torch.no_grad()
def evaluate(
    model: nn.Module,
    n: int = 2048,
    seed: int = 2_000_000,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
) -> tuple[dict[str, float], torch.Tensor]:
    """Generate n points from unseen latent noise, compare them to n fresh target points.

    Returns (metrics, generated_points).
    """
    z = random_input_numbers(n, seed=seed)
    target = two_gaussian(n, seed=seed + 1)
    generated = model(z)
    metrics = {"mmd_test": mmd_loss(generated, target, sigmas=sigmas).item()}
    metrics.update(blob_stats(generated))
    return metrics, generated


def plot_target_vs_generated(target: torch.Tensor, generated: torch.Tensor, title: str = ""):
    """Scatter of target and generated points side by side, plus marginal histograms."""
    t = target.detach().numpy()
    g = generated.detach().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].scatter(t[:, 0], t[:, 1], s=6, alpha=0.4, label="target")
    axes[0].scatter(g[:, 0], g[:, 1], s=6, alpha=0.4, label="generated")
    axes[0].set_aspect("equal")
    axes[0].set_xlim(-2.5, 2.5)
    axes[0].set_ylim(-2, 2)
    axes[0].legend()
    axes[0].set_title(title or "target vs generated")

    for ax, dim, name in ((axes[1], 0, "x"), (axes[2], 1, "y")):
        bins = np.linspace(-2.5, 2.5, 60)
        ax.hist(t[:, dim], bins=bins, alpha=0.5, label="target", density=True)
        ax.hist(g[:, dim], bins=bins, alpha=0.5, label="generated", density=True)
        ax.set_title(f"marginal on {name}")
        ax.legend()
    fig.tight_layout()
    return fig


def plot_loss(history: list[float], floor: float | None = None, title: str = "training loss"):
    """Loss curve on a log scale, with the noise floor as a horizontal line."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history, label="MMD loss (train batch)")
    if floor is not None:
        ax.axhline(floor, color="k", linestyle="--", label=f"noise floor = {floor:.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("MMD")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def summary_table(results: dict):
    """Aggregate a `run_experiment` result into a pandas table: mean +- std per model kind."""
    import pandas as pd

    rows = []
    for run in results["runs"]:
        rows.append({
            "kind": run["kind"],
            "seed": run["seed"],
            "params_quantum": run["params"]["quantum"],
            "params_classical": run["params"]["classical"],
            "mmd_test": run["mmd_test"],
            "frac_left": run["frac_left"],
            "std_left": run["std_left"],
            "std_right": run["std_right"],
            "mean_x_left": run["mean_x_left"],
            "mean_x_right": run["mean_x_right"],
        })
    df = pd.DataFrame(rows)
    agg = df.groupby("kind").agg(["mean", "std"])
    return df, agg


def success_criteria(run: dict, reference: float) -> dict[str, bool]:
    """Phase 1 'definition of done' for one run.

    `reference` is the MMD of a distribution with a 10 % error on the blob positions
    (see `reference_mmd`); the model must do better than that.
    """
    centers_ok = all(
        abs(run[f"mean_x_{s}"] - c) <= 0.1 and abs(run[f"mean_y_{s}"]) <= 0.1
        for s, c in (("left", -1.0), ("right", 1.0))
    )
    return {
        "mmd_below_reference": run["mmd_test"] < reference,
        "balanced_blobs": abs(run["frac_left"] - 0.5) <= 0.05,
        "centers_ok": centers_ok,
        "blob_width_ok": all(abs(run[f"std_{s}"] - BLOB_STD) <= 0.1 for s in ("left", "right")),
    }
