"""Shared numerical routines for the MA550 Allen-Cahn homework."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import splu

N = 64
T_FINAL = 50.0
DT_OVER_DX = 0.20
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def random_initial_condition(seed: int = 0) -> np.ndarray:
    """Mean-zero Gaussian data scaled by epsilon = dx = 1/N."""
    eps = 1.0 / N
    rng = np.random.default_rng(seed)
    u0 = eps * rng.standard_normal((N, N))
    return u0 - u0.mean()


def checkerboard_initial_condition() -> np.ndarray:
    """Smooth checkerboard initial condition with zero normal edge slope."""
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    xx, yy = np.meshgrid(x, x, indexing="ij")
    return np.tanh(2.0 * np.cos(2.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy) / dx)


def neumann_laplacian(n: int, dx: float):
    """Cell-centered five-point Laplacian with reflected Neumann ghosts."""
    main = -2.0 * np.ones(n)
    main[[0, -1]] = -1.0
    d1 = diags([np.ones(n - 1), main, np.ones(n - 1)], [-1, 0, 1], format="csr") / dx**2
    identity = eye(n, format="csr")
    return (kron(identity, d1) + kron(d1, identity)).tocsr()


def reaction_exact(u: np.ndarray, dt: float) -> np.ndarray:
    """Exact pointwise update for u_t = u - u^3."""
    decay = np.exp(-2.0 * dt)
    return u / np.sqrt(u**2 + (1.0 - u**2) * decay)


def mass_correction(u: np.ndarray, target_mass: float, dt: float):
    """Apply the discrete beta correction; return the new field and beta."""
    sqrt_f = 0.5 * np.abs(u**2 - 1.0)
    denominator = float(sqrt_f.sum())
    if denominator <= np.finfo(float).eps:
        if abs(target_mass - float(u.sum())) > 1e-11:
            raise FloatingPointError("Mass correction is singular at pure phases.")
        return u.copy(), 0.0
    beta = (target_mass - float(u.sum())) / (dt * denominator)
    return u + dt * beta * sqrt_f, beta


def simulate(u0: np.ndarray, conservative: bool, label: str) -> dict:
    """Backward-Euler diffusion plus exact reaction to t=50."""
    n = u0.shape[0]
    dx = 1.0 / n
    eps = dx
    nominal_dt = DT_OVER_DX * dx
    steps = int(np.ceil(T_FINAL / nominal_dt))
    dt = T_FINAL / steps
    laplacian = neumann_laplacian(n, dx)
    matrix = eye(n * n, format="csc") - dt * eps**2 * laplacian.tocsc()
    solve_diffusion = splu(matrix).solve

    u = u0.astype(float, copy=True)
    mass0 = float(u.sum())
    times, masses = [0.0], [mass0]
    snapshot_times = [0.0, 1.0, 5.0, 10.0, 20.0, T_FINAL]
    snapshots = [(0.0, u.copy())]
    next_snapshot = 1
    beta_max = 0.0

    for k in range(1, steps + 1):
        u_star = solve_diffusion(u.ravel()).reshape(n, n)
        u_reaction = reaction_exact(u_star, dt)
        if conservative:
            u, beta = mass_correction(u_reaction, mass0, dt)
            beta_max = max(beta_max, abs(beta))
        else:
            u = u_reaction
        time = k * dt
        times.append(time)
        masses.append(float(u.sum()))
        while next_snapshot < len(snapshot_times) and time >= snapshot_times[next_snapshot] - 0.5 * dt:
            snapshots.append((snapshot_times[next_snapshot], u.copy()))
            next_snapshot += 1

    return {
        "label": label,
        "times": np.asarray(times),
        "masses": np.asarray(masses),
        "snapshots": snapshots,
        "mass0": mass0,
        "massf": float(u.sum()),
        "drift": float(u.sum() - mass0),
        "steps": steps,
        "dt": dt,
        "dx": dx,
        "eps": eps,
        "beta_max": beta_max,
    }


def save_run(result: dict) -> None:
    """Save snapshot, mass-history figures, and mass CSV in results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    label = result["label"]

    from matplotlib.colors import LinearSegmentedColormap

    names = {
        "problem1_basic": ("Phase separation from random fluctuations", "Mass evolution under basic splitting"),
        "problem2_conservative": ("Phase separation with conserved mass", "Mass conservation from random initial data"),
        "problem3_checkerboard": ("Relaxation of a symmetric checkerboard", "Mass conservation from checkerboard data"),
    }
    phase_title, mass_title = names[label]
    palette = LinearSegmentedColormap.from_list(
        "phase", ["#244a78", "#78aec5", "#faf8f0", "#dfac70", "#99512f"]
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.55), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (time, field) in zip(axes.flat, result["snapshots"]):
        image = ax.imshow(field.T, origin="lower", extent=(0, 1, 0, 1),
                          cmap=palette, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"$t={time:g}$", fontsize=11, pad=4)
        ax.set(xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.tick_params(labelsize=8, length=2)
        for spine in ax.spines.values():
            spine.set_color("#92999d")
    for ax in axes[-1]:
        ax.set_xlabel("$x$", labelpad=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("$y$", labelpad=0)
    fig.colorbar(image, ax=axes, label=r"Phase field $\phi$", ticks=[-1, 0, 1],
                 shrink=0.77, aspect=23, pad=0.02)
    fig.suptitle(phase_title, fontsize=14, fontweight="medium", color="#24384a")
    fig.savefig(RESULTS_DIR / f"{label}_snapshots.png", dpi=300)
    plt.close(fig)

    residual = result["masses"] - result["mass0"]
    # Show every value for validation in the CSV. Sample the plotted curve for legibility.
    stride = max(1, result["steps"] // 500)
    indices = np.unique(np.r_[np.arange(0, len(residual), stride), len(residual)-1])
    fig, ax = plt.subplots(figsize=(6.5, 2.65), layout="constrained")
    ax.axhline(0, color="#69747a", lw=0.8, ls="--")
    ax.plot(result["times"][indices], residual[indices], color="#17677a", lw=1.3)
    ax.set(xlim=(0, T_FINAL), xlabel=r"Time $t$ (s)", ylabel=r"Mass change $S(t)-S(0)$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
    ax.set_title(mass_title, fontsize=13, pad=9, color="#24384a")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    fig.savefig(RESULTS_DIR / f"{label}_mass.png", dpi=300)
    plt.close(fig)

    with (RESULTS_DIR / f"{label}_mass.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "discrete_mass"])
        writer.writerows(zip(result["times"], result["masses"]))

    print(
        f"{label}: initial mass={result['mass0']:.12e}, "
        f"final mass={result['massf']:.12e}, drift={result['drift']:.3e}"
    )
    print(f"Figures and mass data saved in {RESULTS_DIR}/")
