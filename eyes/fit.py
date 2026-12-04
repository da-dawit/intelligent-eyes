"""Pick the few scalars that are not derived (lam and tau in R, and the stopping threshold eps).

All of them are chosen on held-out clips only. Proposal Sec. 7 says "10% held out for eps".
"""
from __future__ import annotations

import numpy as np

from .belief import posterior
from .controller import Clip, Model, enters, glance_indices, look_indices, observed_R, run
from .correlation import shrink


def fused_nll(clips: list[Clip], model: Model, n_random: int = 2, seed: int = 0) -> float:
    """Mean NLL of the true species under eq. (1), averaged over two observation sets per clip.

    The sets are glances + `n_random` random looks, and glances + every look. The first is
    the regime the eyes work in. The second stresses the within-frame table A.
    """
    rng = np.random.default_rng(seed)
    total = 0.0
    for c in clips:
        K = c.votes.shape[-1]
        votes = c.votes.reshape(-1, K)
        G, Ls = glance_indices(c.T), look_indices(c.T)
        some = list(rng.choice(Ls, size=min(n_random, len(Ls)), replace=False))
        some, every = [i for i in some if enters(c, i)], [i for i in Ls if enters(c, i)]
        for S in (G + some, G + every):
            p = posterior(votes[S], observed_R(c, model, S), model.log_prior, model.ridge)
            total += -np.log(p[c.label] + 1e-12) / 2
    return total / len(clips)


def choose_kappa(clips: list[Clip], model: Model, kappas=(0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), seed: int = 0):
    """Pick kappa (how fast a crop's error variance grows with q(empty)/(1 - q(empty))) by held-out NLL.

    Returns (kappa, {kappa: nll}).
    """
    nll = {}
    for kappa in kappas:
        m = Model(model.A, model.rho, model.log_prior, model.sigma2, model.ridge, tau=model.tau, kappa=kappa)
        nll[kappa] = fused_nll(clips, m, seed=seed)
    return min(nll, key=nll.get), nll


def choose_shrinkage(clips: list[Clip], A: np.ndarray, rho: float, log_prior: np.ndarray, sigma2: float,
                     lambdas=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0), seed: int = 0):
    """Pick lam for A_lam = (1 - lam) A + lam I by held-out NLL. Returns (lam, {lam: nll})."""
    nll = {lam: fused_nll(clips, Model(shrink(A, lam), rho, log_prior, sigma2), seed=seed) for lam in lambdas}
    return min(nll, key=nll.get), nll


def choose_R(clips: list[Clip], A: np.ndarray, rho: float, log_prior: np.ndarray, sigma2: float,
             lambdas=(0.0, 0.2, 0.4, 0.6, 0.8), taus=(0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2), seed: int = 0):
    """Pick (lam, tau) of R = T_rho kron A_lam + tau 1_c 1_c^T by held-out NLL.

    Returns (lam, tau, {"lam,tau": nll}).
    """
    nll = {f"{lam},{tau}": fused_nll(clips, Model(shrink(A, lam), rho, log_prior, sigma2, tau=tau), seed=seed)
           for lam in lambdas for tau in taus}
    best = min(nll, key=nll.get)
    lam, tau = map(float, best.split(","))
    return lam, tau, nll


def output_temperature(P: np.ndarray, y: np.ndarray, grid=np.geomspace(0.5, 6.0, 60)) -> float:
    """Temperature of the final beliefs P (n, K) with the lowest NLL of the true species y, on held-out clips.

    soften(P, T) keeps the order of the species, so it changes how sure a method says it is and not what it predicts.
    """
    idx = np.arange(len(y))
    return float(min(grid, key=lambda T: -np.log(soften(P, T)[idx, y] + 1e-12).mean()))


def soften(P: np.ndarray, T: float) -> np.ndarray:
    """p^(1/T), normalised along the last axis."""
    s = np.log(np.maximum(P, 1e-300)) / T
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


def choose_eps(clips: list[Clip], model: Model, budget: int, grid=None, tol: float = 0.005, seed: int = 0,
               rule: str = "eig"):
    """Largest eps whose held-out accuracy is within `tol` of never stopping early.

    Returns (eps, table) with table[eps] = (accuracy, mean passes).
    """
    grid = grid if grid is not None else [0.0, 1e-3, 3e-3, 0.01, 0.02, 0.05, 0.1, 0.2]
    labels = np.array([c.label for c in clips])
    table = {}
    for eps in grid:
        rng = np.random.default_rng(seed)
        out = [run(c, model, rule, budget=budget, eps=eps, rng=rng) for c in clips]
        table[eps] = (float(np.mean([o.pred for o in out] == labels)), float(np.mean([o.passes for o in out])))
    base = table[grid[0]][0]
    ok = [e for e in grid if table[e][0] >= base - tol]
    return max(ok), table
