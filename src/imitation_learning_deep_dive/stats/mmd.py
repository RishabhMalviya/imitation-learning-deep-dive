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


def _get_root_figure(ax: Axes) -> Figure:
    root_fig = ax.get_figure(root=True)
    if not isinstance(root_fig, Figure):
        raise TypeError("Expected ax to belong to a top-level matplotlib Figure.")
    return root_fig


def subsample_pair(
    p: np.ndarray,
    q: np.ndarray,
    *,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically subsample P and Q to at most max_samples points each."""
    p_arr = np.asarray(p, dtype=np.float32)
    q_arr = np.asarray(q, dtype=np.float32)
    if max_samples is None:
        return p_arr, q_arr

    rng = np.random.default_rng(seed)
    if len(p_arr) > max_samples:
        p_arr = p_arr[rng.choice(len(p_arr), size=max_samples, replace=False)]
    if len(q_arr) > max_samples:
        q_arr = q_arr[rng.choice(len(q_arr), size=max_samples, replace=False)]
    return p_arr, q_arr


def compute_gram_matrices(
    p: np.ndarray,
    q: np.ndarray,
    sigma_multipliers: list[float] | None = DEFAULT_SIGMA_MULTIPLIERS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute multi-scale RBF Gram blocks (k_pp, k_qq, k_pq)."""
    p_arr = np.asarray(p, dtype=np.float32)
    q_arr = np.asarray(q, dtype=np.float32)

    median_dist = np.median(pdist(p_arr, metric="euclidean"))
    sigmas = median_dist * np.asarray(sigma_multipliers, dtype=np.float32)

    kernel = GaussianRBF(sigma=sigmas)
    k_pp = kernel(p_arr, p_arr)
    k_qq = kernel(q_arr, q_arr)
    k_pq = kernel(p_arr, q_arr)

    return k_pp, k_qq, k_pq


def compute_witness_scores(
    k_pp: np.ndarray,
    k_qq: np.ndarray,
    k_pq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leave-one-out witness scores f*(z) for samples in P and Q."""
    n, m = k_pp.shape[0], k_qq.shape[0]
    if n < 2 or m < 2:
        raise ValueError("Each sample must contain at least 2 points for leave-one-out scores.")

    scores_p = (k_pp.sum(axis=1) - 1.0) / (n - 1) - k_pq.mean(axis=1)
    scores_q = k_pq.mean(axis=0) - (k_qq.sum(axis=1) - 1.0) / (m - 1)
    return scores_p, scores_q


def compute_mmd_over_time(
    p_by_timestep: dict[int, np.ndarray],
    q_by_timestep: dict[int, np.ndarray],
    *,
    squared: bool = False
) -> dict[int, float]:
    """Compute two-sample MMD (or MMD^2) at each common timestep with >= 2 samples in both sets."""
    common_ts = sorted(set(p_by_timestep) & set(q_by_timestep))
    result: dict[int, float] = {}
    for ts in common_ts:
        p_t, q_t = p_by_timestep[ts], q_by_timestep[ts]
        if len(p_t) < 2 or len(q_t) < 2:
            continue
        result[ts] = compute_mmd(
            p_t,
            q_t,
            squared=squared,
        )
    return result


def compute_mmd(
    p: np.ndarray,
    q: np.ndarray,
    *,
    squared: bool = True,
    gram_matrices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
) -> float:
    """Compute the unbiased two-sample MMD^2 (or clamped MMD) between P and Q."""
    k_pp, k_qq, k_pq = (
        gram_matrices
        if gram_matrices is not None
        else compute_gram_matrices(p, q)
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
    gram_matrices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    p_label: str = "P (reference)",
    q_label: str = "Q (test)",
    title: str = "Witness Score Distributions (P vs. Q)",
    left_note: str | None = None,
    right_note: str | None = None,
    ax: Axes | None = None,
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot smooth leave-one-out witness score KDE curves for P and Q."""
    k_pp, k_qq, k_pq = (
        gram_matrices
        if gram_matrices is not None
        else compute_gram_matrices(p, q)
    )
    scores_p, scores_q = compute_witness_scores(k_pp, k_qq, k_pq)

    all_scores = np.concatenate([scores_p, scores_q])
    grid = np.linspace(all_scores.min(), all_scores.max(), 300)
    density_p = gaussian_kde(scores_p)(grid)
    density_q = gaussian_kde(scores_q)(grid)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
    else:
        fig = _get_root_figure(ax)

    ax.plot(grid, density_p, color="tab:blue", lw=2, label=p_label)
    ax.fill_between(grid, density_p, color="tab:blue", alpha=0.2)
    ax.plot(grid, density_q, color="tab:orange", lw=2, label=q_label)
    ax.fill_between(grid, density_q, color="tab:orange", alpha=0.2)
    ax.axvline(0.0, color="gray", linestyle="--", lw=1)
    ax.set_xlabel("Leave-one-out witness score  f*(z)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()

    if left_note or right_note:
        if left_note:
            ax.annotate(
                "",
                xy=(0.0, -0.20),
                xytext=(0.46, -0.20),
                xycoords="axes fraction",
                annotation_clip=False,
                arrowprops={"arrowstyle": "->", "color": "tab:orange", "lw": 1.5},
            )
            ax.text(
                0.23,
                -0.23,
                left_note,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                color="tab:orange",
            )
        if right_note:
            ax.annotate(
                "",
                xy=(1.0, -0.20),
                xytext=(0.54, -0.20),
                xycoords="axes fraction",
                annotation_clip=False,
                arrowprops={"arrowstyle": "->", "color": "tab:blue", "lw": 1.5},
            )
            ax.text(
                0.77,
                -0.23,
                right_note,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                color="tab:blue",
            )
        fig.subplots_adjust(bottom=0.26)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax


def plot_gram_heatmaps(
    p: np.ndarray,
    q: np.ndarray,
    *,
    gram_matrices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    midpoint: float | None = None,
    p_label: str = "P",
    q_label: str = "Q",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> tuple[Figure, np.ndarray]:
    """Visualize k_pp, k_qq, and k_pq side by side on a shared color scale."""
    k_pp, k_qq, k_pq = (
        gram_matrices
        if gram_matrices is not None
        else compute_gram_matrices(p, q)
    )

    vmin = float(min(k_pp.min(), k_qq.min(), k_pq.min()))
    vmax = float(max(k_pp.max(), k_qq.max(), k_pq.max()))
    vcenter = 0.4 * (vmin + vmax) if midpoint is None else midpoint
    norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    panels = [
        (k_pp, f"K_pp (within {p_label})", f"{p_label} index", f"{p_label} index"),
        (k_qq, f"K_qq (within {q_label})", f"{q_label} index", f"{q_label} index"),
        (k_pq, f"K_pq ({p_label} vs. {q_label})", f"{q_label} index", f"{p_label} index"),
    ]

    image = None
    for ax, (matrix, panel_title, xlabel, ylabel) in zip(axes, panels, strict=True):
        image = ax.imshow(
            matrix,
            cmap="berlin_r",
            norm=norm,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(panel_title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    if title is not None:
        fig.suptitle(title)

    fig.colorbar(image, ax=axes, label="Kernel similarity", shrink=0.9)

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, axes


def plot_mmd_over_time(
    mmd_by_timestep: dict[int, float],
    *,
    squared: bool = False,
    title: str = "State Distribution MMD Over Time",
    ax: Axes | None = None,
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot per-timestep MMD (or MMD^2) between two state distributions."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = _get_root_figure(ax)

    ts = sorted(mmd_by_timestep)
    values = [mmd_by_timestep[t] for t in ts]
    ax.plot(ts, values, label="Oracle vs. BC Agent")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("MMD² (unbiased)" if squared else "MMD (clamped)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_samples, n_dims, n_shifted = 500, 16, 12

    p_dummy = rng.normal(0.0, 0.5, size=(n_samples, n_dims)).astype(np.float32)
    shift = np.zeros(n_dims, dtype=np.float32)
    shift[:n_shifted] = 2.0
    q_dummy = rng.normal(shift, 0.5, size=(n_samples, n_dims)).astype(np.float32)

    gram_matrices = compute_gram_matrices(p_dummy, q_dummy)

    mmd_sq = compute_mmd(p_dummy, q_dummy, squared=True, gram_matrices=gram_matrices)
    mmd_val = compute_mmd(p_dummy, q_dummy, squared=False, gram_matrices=gram_matrices)
    print(f"Unbiased MMD^2: {mmd_sq:.6f}")
    print(f"Clamped MMD:    {mmd_val:.6f}")

    plot_witness_kde(p_dummy, q_dummy, gram_matrices=gram_matrices, save_path="witness_kde.png")
    plot_gram_heatmaps(p_dummy, q_dummy, gram_matrices=gram_matrices, save_path="gram_heatmaps.png")
    plt.close('all')
