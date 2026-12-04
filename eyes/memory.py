"""Visit memory. An animal that triggered the camera a minute ago is probably still there.

Every clip used to start from the same prior pi(y). Here the belief is carried from clip to clip of one
camera by a Bayes filter. Let v(gap) be the probability that a clip still belongs to the visit of the
clip before it. If it does, the species is the same. If not, a new animal comes from pi. So

    pi_n(y) = v(gap) p_{n-1}(y) + (1 - v(gap)) pi(y)             (predict)
    p_n(y)  propto  pi_n(y) exp( evidence_n(y) )                 (update, eq. 1)

v is measured on the labels of the training cameras. Two clips in a row show the same species with probability

    s(gap) = v(gap) + (1 - v(gap)) r_inf,       v(gap) = v0 exp( -(gap / tau)^k )

where r_inf is the chance that a new visit brings the same species again (the habit of the place).
Only v is carried forward. Carrying r_inf too would keep an old mistake alive for days.

Clips of one visit look alike, so their evidence repeats itself. The memory keeps a softened belief,
with the evidence scaled by gamma <= 1 (fitted on held-out cameras). It is used only for the next prior.
Clips are taken in the order they end, so a clip uses finished clips only. No label and no extra encoder
pass is used at test time.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .belief import softmax
from .controller import Clip, Model, Outcome, run


@dataclass(frozen=True)
class VisitCurve:
    v0: float        # P(same visit) right after a clip
    tau: float       # hours
    k: float         # shape of the decay
    r_inf: float     # P(a new visit shows the same species)

    def visit(self, gap_hours):
        return self.v0 * np.exp(-(np.maximum(gap_hours, 0.0) / self.tau) ** self.k)

    def same_species(self, gap_hours):
        v = self.visit(gap_hours)
        return v + (1 - v) * self.r_inf


def fit_visit_curve(same: np.ndarray, gap_hours: np.ndarray) -> VisitCurve:
    """Maximum likelihood on consecutive clips of the training cameras.

    same (N,) says if the two clips show the same species, gap_hours (N,) is the time between them.
    """
    same = np.asarray(same, dtype=bool)
    gap = np.asarray(gap_hours, dtype=float)

    def curve(z):
        sig = 1.0 / (1.0 + np.exp(-z[:2]))
        return VisitCurve(float(sig[0]), float(np.exp(z[2])), float(np.exp(z[3])), float(sig[1]))

    def nll(z):
        s = np.clip(curve(z).same_species(gap), 1e-9, 1 - 1e-9)
        return -np.mean(np.where(same, np.log(s), np.log(1 - s)))

    starts = ([3.0, -1.0, 0.0, 0.0], [4.0, -1.0, 1.0, -0.5], [4.0, -1.0, -2.0, -0.5])
    return curve(min((minimize(nll, z, method="Nelder-Mead", options=dict(maxiter=4000)) for z in starts),
                     key=lambda r: r.fun).x)


class VisitMemory:
    """The belief one camera carries from clip to clip."""

    def __init__(self, log_prior: np.ndarray, curve: VisitCurve, gamma: float):
        pi = np.exp(log_prior)
        self.pi, self.curve, self.gamma = pi / pi.sum(), curve, gamma
        self.p, self.end = None, None

    def prior(self, start: float) -> np.ndarray:
        """log pi_n for a clip that starts at `start` (hours)."""
        if self.p is None:
            return np.log(self.pi)
        v = self.curve.visit(start - self.end)
        return np.log(v * self.p + (1 - v) * self.pi)

    def update(self, p: np.ndarray, log_prior: np.ndarray, end: float) -> None:
        """After a clip. p is its belief, log_prior the prior it started from, end its last frame (hours)."""
        evidence = np.log(np.maximum(p, 1e-300)) - log_prior
        self.p = softmax(log_prior + self.gamma * evidence)
        self.end = end if self.end is None else max(self.end, end)


def run_camera(clips: list[Clip], model: Model, curve: VisitCurve, gamma: float, rule: str, budget: int,
               eps: float = 0.0, rng: np.random.Generator | None = None) -> list[tuple[Clip, Outcome]]:
    """Run one method on all clips of one camera with visit memory. The looks are chosen with the carried prior."""
    memory = VisitMemory(model.log_prior, curve, gamma)
    out = []
    for c in sorted(clips, key=lambda c: (c.end, c.start, c.clip_id)):
        lp = memory.prior(c.start)
        o = run(c, dataclasses.replace(model, log_prior=lp), rule, budget=budget, eps=eps, rng=rng)
        memory.update(o.p, lp, c.end)
        out.append((c, o))
    return out


def by_camera(clips: list[Clip]) -> list[list[Clip]]:
    cams: dict = {}
    for c in clips:
        cams.setdefault(c.camera, []).append(c)
    return list(cams.values())


def choose_gamma(clips: list[Clip], model: Model, curve: VisitCurve, rule: str, budget: int = 2,
                 grid=(0.25, 0.5, 0.75, 1.0)):
    """gamma with the lowest NLL of the true species on held-out cameras. Returns (gamma, {gamma: nll})."""
    nll = {}
    for g in grid:
        o = [x for cam in by_camera(clips) for x in run_camera(cam, model, curve, g, rule, budget)]
        nll[g] = float(np.mean([-np.log(out.p[c.label] + 1e-12) for c, out in o]))
    return min(nll, key=nll.get), nll


def choose_eps_memory(clips: list[Clip], model: Model, curve: VisitCurve, gamma: float, rule: str, budget: int,
                      grid=(0.0, 1e-3, 3e-3, 0.01, 0.02, 0.05, 0.1, 0.2), tol: float = 0.005):
    """As choose_eps, with the memory on. Largest eps whose held-out accuracy is within tol of never stopping."""
    table = {}
    for eps in grid:
        o = [x for cam in by_camera(clips) for x in run_camera(cam, model, curve, gamma, rule, budget, eps)]
        table[eps] = (float(np.mean([out.pred == c.label for c, out in o])), float(np.mean([out.passes for _, out in o])))
    return max(e for e in grid if table[e][0] >= table[grid[0]][0] - tol), table
