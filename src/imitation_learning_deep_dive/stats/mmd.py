"""Multi-scale Gaussian RBF MMD computation and diagnostic visualizations.

Standalone NumPy/SciPy/Matplotlib module.
"""

from pathlib import Path

from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import gaussian_kde

DEFAULT_SIGMA_MULTIPLIERS: list[float] = [0.25, 0.5, 1.0, 2.0, 4.0]


class GaussianRBF:
    """Multi-scale Gaussian RBF kernel operating on NumPy arrays."""

    def __init__(self, sigma: list[float] | np.ndarray) -> None:
        sigmas = np.atleast_1d(np.asarray(sigma, dtype=np.float32)).reshape(-1)
        if np.any(sigmas <= 0.0):
            raise ValueError("All sigma bandwidth values must be strictly positive.")
        self._gamma = (1.0 / (2.0 * sigmas**2)).astype(np.float32)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        sq_dists = cdist(x_arr, y_arr, metric="sqeuclidean").astype(np.float32)
        return np.exp(-sq_dists[..., None] * self._gamma).mean(axis=-1, dtype=np.float32)


def compute_gram_blocks(
    p: np.ndarray,
    q: np.ndarray,
    sigma_multipliers: list[float] | None = None,
    sigmas: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute multi-scale RBF Gram blocks (k_pp, k_qq, k_pq)."""
    p_arr = np.asarray(p, dtype=np.float32)
    q_arr = np.asarray(q, dtype=np.float32)

    if sigmas is None:
        multipliers = (
            DEFAULT_SIGMA_MULTIPLIERS
            if sigma_multipliers is None
            else sigma_multipliers
        )
        median_dist = float(np.median(pdist(p_arr, metric="euclidean")))
        sigmas_arr = median_dist * np.asarray(multipliers, dtype=np.float32)
    else:
        sigmas_arr = np.asarray(sigmas, dtype=np.float32)

    kernel = GaussianRBF(sigma=sigmas_arr)
    k_pp = kernel(p_arr, p_arr)
    k_qq = kernel(q_arr, q_arr)
    k_pq = kernel(p_arr, q_arr)

    return k_pp, k_qq, k_pq


def compute_mmd(
    p: np.ndarray,
    q: np.ndarray,
    *,
    squared: bool = True,
    gram_blocks: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    sigma_multipliers: list[float] | None = None,
    sigmas: np.ndarray | None = None,
) -> float:
    """Compute the unbiased two-sample MMD^2 (or clamped MMD) between P and Q."""
    k_pp, k_qq, k_pq = (
        gram_blocks
        if gram_blocks is not None
        else compute_gram_blocks(p, q, sigma_multipliers=sigma_multipliers, sigmas=sigmas)
    )
    n, m = k_pp.shape[0], k_qq.shape[0]
    if n < 2 or m < 2:
        raise ValueError("Each sample must contain at least 2 points for unbiased MMD.")

    # Subtract self-similarity diagonal entries (k(x_i, x_i) = 1.0)
    mean_pp = (float(k_pp.sum()) - n) / (n * (n - 1))
    mean_qq = (float(k_qq.sum()) - m) / (m * (m - 1))
    mmd_sq = mean_pp + mean_qq - 2.0 * float(k_pq.mean())

    return mmd_sq if squared else float(np.sqrt(max(mmd_sq, 0.0)))


def plot_witness_kde(
    p: np.ndarray,
    q: np.ndarray,
    *,
    gram_blocks: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    sigma_multipliers: list[float] | None = None,
    sigmas: np.ndarray | None = None,
    ax: Axes | None = None,
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot smooth leave-one-out witness score KDE curves for P and Q."""
    k_pp, k_qq, k_pq = (
        gram_blocks
        if gram_blocks is not None
        else compute_gram_blocks(p, q, sigma_multipliers=sigma_multipliers, sigmas=sigmas)
    )
    n, m = k_pp.shape[0], k_qq.shape[0]
    if n < 2 or m < 2:
        raise ValueError("Each sample must contain at least 2 points for leave-one-out scores.")

    scores_p = (k_pp.sum(axis=1) - 1.0) / (n - 1) - k_pq.mean(axis=1)
    scores_q = k_pq.mean(axis=0) - (k_qq.sum(axis=1) - 1.0) / (m - 1)

    all_scores = np.concatenate([scores_p, scores_q])
    grid = np.linspace(all_scores.min(), all_scores.max(), 300)
    density_p = gaussian_kde(scores_p)(grid)
    density_q = gaussian_kde(scores_q)(grid)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    else:
        root_fig = ax.figure(root=True)
        if not isinstance(root_fig, Figure):
            raise TypeError("Expected ax to belong to a top-level matplotlib Figure.")
        fig = root_fig

    ax.plot(grid, density_p, color="tab:blue", lw=2, label="P (reference)")
    ax.fill_between(grid, density_p, color="tab:blue", alpha=0.2)
    ax.plot(grid, density_q, color="tab:orange", lw=2, label="Q (test)")
    ax.fill_between(grid, density_q, color="tab:orange", alpha=0.2)
    ax.axvline(0.0, color="gray", linestyle="--", lw=1)
    ax.set_xlabel("Leave-one-out witness score  f*(z)")
    ax.set_ylabel("Density")
    ax.set_title("Witness Score Distributions (P vs. Q)")
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax


def plot_gram_heatmaps(
    p: np.ndarray,
    q: np.ndarray,
    *,
    gram_blocks: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    sigma_multipliers: list[float] | None = None,
    sigmas: np.ndarray | None = None,
    midpoint: float | None = None,
    save_path: str | Path | None = None,
) -> tuple[Figure, np.ndarray]:
    """Visualize k_pp, k_qq, and k_pq side by side on a shared color scale."""
    k_pp, k_qq, k_pq = (
        gram_blocks
        if gram_blocks is not None
        else compute_gram_blocks(p, q, sigma_multipliers=sigma_multipliers, sigmas=sigmas)
    )

    vmin = float(min(k_pp.min(), k_qq.min(), k_pq.min()))
    vmax = float(max(k_pp.max(), k_qq.max(), k_pq.max()))
    vcenter = 0.4 * (vmin + vmax) if midpoint is None else midpoint
    norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    panels = [
        (k_pp, "K_pp (within P)", "P index", "P index"),
        (k_qq, "K_qq (within Q)", "Q index", "Q index"),
        (k_pq, "K_pq (P vs. Q)", "Q index", "P index"),
    ]

    image = None
    for ax, (matrix, title, xlabel, ylabel) in zip(axes, panels, strict=True):
        image = ax.imshow(
            matrix,
            cmap="berlin_r",
            norm=norm,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    fig.colorbar(image, ax=axes, label="Kernel similarity", shrink=0.9)

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, axes


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_samples, n_dims, n_shifted = 500, 16, 12

    p_dummy = rng.normal(0.0, 0.5, size=(n_samples, n_dims)).astype(np.float32)
    shift = np.zeros(n_dims, dtype=np.float32)
    shift[:n_shifted] = 2.0
    q_dummy = rng.normal(shift, 0.5, size=(n_samples, n_dims)).astype(np.float32)

    blocks = compute_gram_blocks(p_dummy, q_dummy)

    mmd_sq = compute_mmd(p_dummy, q_dummy, squared=True, gram_blocks=blocks)
    mmd_val = compute_mmd(p_dummy, q_dummy, squared=False, gram_blocks=blocks)
    print(f"Unbiased MMD^2: {mmd_sq:.6f}")
    print(f"Clamped MMD:    {mmd_val:.6f}")

    plot_witness_kde(p_dummy, q_dummy, gram_blocks=blocks, save_path="witness_kde.png")
    plot_gram_heatmaps(p_dummy, q_dummy, gram_blocks=blocks, save_path="gram_heatmaps.png")
    plt.close('all')
