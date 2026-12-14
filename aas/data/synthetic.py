"""Synthetic non-stationary regression streams (scenarios S0-S5).

Y_t = X_t' beta_t + g_t(X_t) + sigma_t * eps_t
beta_t = beta_{z_t} + u_t,   u_t = phi u_{t-1} + eta_t   (AR(1) wobble)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SCENARIOS = ["S0", "S1", "S2", "S3", "S4", "S5"]


@dataclass
class Stream:
    """A fully materialised data stream. Labels are *revealed* by the engine with a delay."""

    X: np.ndarray  # (T, d)
    y: np.ndarray  # (T,)
    regime: np.ndarray  # (T,) int regime id (0 if unknown)
    change_points: list[int]
    name: str
    delay: int = 0
    warmup: int = 500
    meta: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.y)

    @property
    def d(self) -> int:
        return self.X.shape[1]


def _sparse_beta(rng: np.random.Generator, d: int, k: int, scale: float = 1.0) -> np.ndarray:
    beta = np.zeros(d)
    idx = rng.choice(d, size=min(k, d), replace=False)
    beta[idx] = rng.normal(0, scale, size=len(idx))
    return beta


def _design(rng: np.random.Generator, T: int, d: int, rho: float = 0.3) -> np.ndarray:
    """Gaussian covariates with Toeplitz correlation rho^|i-j|."""
    cov = rho ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
    L = np.linalg.cholesky(cov)
    return rng.standard_normal((T, d)) @ L.T


def _nonlinear(X: np.ndarray) -> np.ndarray:
    # uses the first three coordinates only; scale comparable to the linear signal
    return 2.0 * np.sin(X[:, 0] * X[:, 1]) + 1.0 * (X[:, 2] ** 2 - 1.0)


def make_stream(
    scenario: str,
    d: int = 20,
    T: int = 6000,
    seed: int = 0,
    delay: int = 0,
    warmup: int = 500,
    change_points: tuple[int, int] | None = None,
    k_active: int | None = None,
) -> Stream:
    """Generate one scenario. Regime ids and change points are returned for the oracle/metrics only."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}")
    rng = np.random.default_rng(seed)
    cp1, cp2 = change_points or (T // 3, 2 * T // 3)
    k = k_active or min(d, 8)
    X = _design(rng, T, d)
    t = np.arange(T)
    betas = [_sparse_beta(rng, d, k) for _ in range(3)]
    sigma = np.ones(T)
    g = np.zeros(T)
    phi, eta_sd = 0.0, 0.0  # AR(1) wobble off by default

    if scenario == "S0":
        regime = np.zeros(T, dtype=int)
        B = np.tile(betas[0], (T, 1))
        cps: list[int] = []
    elif scenario == "S1":  # abrupt A -> B -> C
        regime = (t >= cp1).astype(int) + (t >= cp2).astype(int)
        B = np.stack([betas[r] for r in regime])
        cps = [cp1, cp2]
    elif scenario == "S2":  # gradual A -> B over [cp1, cp2]
        w = np.clip((t - cp1) / (cp2 - cp1), 0.0, 1.0)
        B = (1 - w)[:, None] * betas[0] + w[:, None] * betas[1]
        regime = (t >= cp1).astype(int) + (t >= cp2).astype(int)
        cps = [cp1, cp2]
    elif scenario == "S3":  # recurring A -> B -> A
        regime = np.where((t >= cp1) & (t < cp2), 1, 0)
        B = np.stack([betas[r] for r in regime])
        cps = [cp1, cp2]
    elif scenario == "S4":  # structural: linear -> linear + nonlinear -> mostly nonlinear
        regime = (t >= cp1).astype(int) + (t >= cp2).astype(int)
        B = np.stack([betas[0], 0.7 * betas[0], 0.3 * betas[0]])[regime]
        gx = _nonlinear(X)
        g = np.where(regime == 0, 0.0, np.where(regime == 1, 1.0, 2.0)) * gx
        cps = [cp1, cp2]
    else:  # S5: sparse high-dim, heteroskedastic, abrupt drift + variance jump, AR(1) wobble
        regime = (t >= cp1).astype(int) + (t >= cp2).astype(int)
        B = np.stack([betas[0], betas[1], betas[1]])[regime]
        sigma = (0.5 + 0.5 * np.abs(X[:, 0])) * np.where(regime == 2, 2.0, 1.0)
        phi, eta_sd = 0.9, 0.05
        cps = [cp1, cp2]

    if eta_sd > 0:
        u = np.zeros(d)
        U = np.zeros((T, d))
        for s in range(T):
            u = phi * u + rng.normal(0, eta_sd, size=d)
            U[s] = u
        B = B + U

    eps = rng.standard_normal(T)
    y = np.einsum("ij,ij->i", X, B) + g + sigma * eps
    return Stream(
        X=X, y=y, regime=regime, change_points=cps, name=scenario, delay=delay, warmup=warmup,
        meta={"d": d, "T": T, "seed": seed, "sigma_mean": float(sigma.mean())},
    )
