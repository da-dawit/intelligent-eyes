"""The eyes. Glance at every frame, then take looks where and when they are worth most.

The loop (proposal Fig. 3):
    1. glance at all T frames and combine the votes with eq. (1)
    2. for every candidate look (f, k), predict what it would add (eq. 2 + Prop. 4.1)
    3. score the candidates (EIG by eq. 3, or a baseline rule) and take the best one
    4. stop when the budget is spent or the best EIG falls below eps

All encoder outputs are cached, so taking a look means reading its vote from the cache and
counting one encoder pass. The baselines run through the same loop with a different
scoring rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .belief import add_one_look_terms, softmax, scores
from .correlation import clip_correlation
from .eig import eig_closed_form, eig_monte_carlo, kl
from .geometry import N_POS
from .predictor import condition_on_looks, condition_on_looks_het


@dataclass
class Clip:
    """Everything the controller may read about one clip (all from the cache)."""
    votes: np.ndarray                 # (T, 10, K) vote of every observation
    mu: np.ndarray                    # (T, 10, K) predicted votes (eq. 2), position 0 unused
    label: int = -1
    clip_id: str = ""
    camera: int = -1
    look_scores: dict = field(default_factory=dict)   # name -> (T, 9) scores for B3/B4
    p_animal: np.ndarray | None = None  # (T, 9) P(crop shows the animal), from the glance (eig_mix)
    mu_animal: np.ndarray | None = None # (T, 9, K) predicted vote if it does (eig_mix)
    gate: np.ndarray | None = None      # (T, 9) bool, True if a taken crop shows the animal
                                        # (by its own classifier). Gated fusion leaves the other
                                        # looks out of eq. (1). None means every look enters.
    q_empty: np.ndarray | None = None   # (T, 9) q(empty | crop) from the crop's own classifier,
                                        # read only after the look is taken (reliability in R)
    sigma2_crop: np.ndarray | None = None  # (T, 9) prediction error variance of eq. (2) for each crop.
                                           # None means one shared sigma2 (model.sigma2)
    vote_empty: np.ndarray | None = None   # (K,) vote of a look that shows nothing. None means 0 for every species
    start: float = 0.0                  # time of the first and last frame in hours (visit memory)
    end: float = 0.0

    @property
    def T(self) -> int:
        return self.votes.shape[0]


@dataclass
class Model:
    """Fitted pieces shared by all clips."""
    A: np.ndarray                     # (10, 10) position repetition table
    rho: float                        # frame-to-frame repetition
    log_prior: np.ndarray             # (K,) log pi(y)
    sigma2: float                     # prediction error variance of eq. (2)
    ridge: float = 1e-6
    tau: float = 0.0                  # error shared by all crop votes of a clip (clip_correlation)
    kappa: float = 0.0                # reliability: a taken crop gets extra independent error variance
                                      # kappa * q/(1-q), q = q(empty | crop). 0 means none
    _R_cache: dict = field(default_factory=dict, repr=False)

    def R(self, T: int) -> np.ndarray:
        if T not in self._R_cache:
            self._R_cache[T] = clip_correlation(T, self.A, self.rho, self.tau)
        return self._R_cache[T]

    @staticmethod
    def independent(log_prior, sigma2, ridge=1e-6) -> "Model":
        """Eyes without R. Every observation is treated as independent (R = I)."""
        return Model(np.eye(N_POS), 0.0, log_prior, sigma2, ridge)


@dataclass
class Outcome:
    pred: int
    p: np.ndarray                     # final belief (K,)
    looks: list                       # [(f, k), ...] in the order taken
    passes: int                       # encoder passes used = T glances + looks
    best_eig: list                    # best EIG at each decision (nan for non-EIG rules)
    stopped: bool                     # stopped by eps before the budget ran out
    first_step: dict | None = None    # predicted vs realised gains at the first decision


def enters(clip: Clip, i: int) -> bool:
    """True if observation i enters eq. (1). Glances always do, looks unless gated out as background."""
    k = i % N_POS
    return clip.gate is None or k == 0 or bool(clip.gate[i // N_POS, k - 1])


def extra_noise(clip: Clip, model: Model, idx) -> np.ndarray:
    """Extra independent error variance of each observation (0 for glances).

    A taken crop that its own classifier thinks is background is a nearly empty measurement:
    its error is the usual one plus independent noise that grows with the odds q/(1-q) that it
    shows no animal. So R_S becomes R_S + diag(kappa q/(1-q)). As the extra noise grows, the
    crop's weight in w = R_S^{-1} 1 goes to 0 and the other weights return to what they were,
    instead of the crop's near-zero vote counting as evidence against the glance.
    """
    idx = np.asarray(idx, dtype=int)
    x = np.zeros(len(idx))
    if model.kappa <= 0 or clip.q_empty is None:
        return x
    k = idx % N_POS
    crop = k > 0
    q = np.clip(clip.q_empty[idx[crop] // N_POS, k[crop] - 1], 1e-4, 1 - 1e-4)
    x[crop] = model.kappa * q / (1.0 - q)
    return x


def crop_sigma2(clip: Clip, idx) -> np.ndarray:
    """Per-crop prediction error variance of eq. (2) for look indices idx."""
    idx = np.asarray(idx, dtype=int)
    return clip.sigma2_crop[idx // N_POS, idx % N_POS - 1] if len(idx) else np.zeros(0)


def observed_R(clip: Clip, model: Model, S) -> np.ndarray:
    """R_S for observations already taken, plus the extra noise of unreliable crops (extra_noise)."""
    return model.R(clip.T)[np.ix_(S, S)] + np.diag(extra_noise(clip, model, S))


def glance_indices(T: int) -> list[int]:
    return [f * N_POS for f in range(T)]


def look_indices(T: int) -> list[int]:
    return [f * N_POS + k for f in range(T) for k in range(1, N_POS)]


def candidate_terms(clip: Clip, model: Model, S: list[int], L: list[int], C: list[int], parts: bool = False):
    """Score shifts of the candidates C given observations S (L = the looks in S).

    Returns
        s      (K,)          current scores, p = softmax(s)
        m, v   (C, K), (C,)  mean and variance of each candidate's score shift Delta
        shift  (C, K)        the actual shift each candidate would cause (only for evaluation)

    parts=True also returns (c, implied, correction), which eig_mix needs for its two
    branches. These are c_j of Prop. 4.1, what S implies about each candidate (a_j^T l_S),
    and how conditioning on the taken looks moved each prediction (Prop. 5.1).
    """
    R = model.R(clip.T)
    K = clip.votes.shape[-1]
    votes = clip.votes.reshape(-1, K)
    mu = clip.mu.reshape(-1, K)
    R_SS = observed_R(clip, model, S)
    R_SC = R[np.ix_(S, C)]                    # a candidate counts as an animal crop (no extra noise) until taken
    s = scores(votes[S], R_SS, model.log_prior, model.ridge)

    a, _, c = add_one_look_terms(R_SS, R_SC, model.ridge, np.diag(R)[C])   # Prop. 4.1
    implied = a.T @ votes[S]                                               # (C, K)
    R_LC = R[np.ix_(L, C)]
    R_LL = observed_R(clip, model, L)
    if clip.sigma2_crop is None:
        mu_c, var_c = condition_on_looks(mu[C], model.sigma2, R_LC, R_LL, votes[L], mu[L], model.ridge)  # Prop. 5.1
    else:
        mu_c, var_c = condition_on_looks_het(mu[C], crop_sigma2(clip, C), crop_sigma2(clip, L),
                                             R_LC, R_LL, votes[L], mu[L], model.ridge)
    m = c[:, None] * (mu_c - implied)                                      # Cor. 5.2
    v = c ** 2 * var_c
    shift = c[:, None] * (votes[C] - implied)                              # exact, given R
    if parts:
        return s, m, v, shift, (c, implied, mu_c - mu[C])
    return s, m, v, shift


def eig_mixture(p: np.ndarray, c: np.ndarray, implied: np.ndarray, correction: np.ndarray, v: np.ndarray,
                p_animal: np.ndarray, mu_animal: np.ndarray, gated: bool = False, vote_empty=0.0) -> np.ndarray:
    """EIG of a look whose vote has two branches.

    Either the crop shows the animal (probability p_animal, predicted vote mu_animal) or
    only background (vote vote_empty, 0 on iWildCam, see eyes/boxes.py). Then

        EIG = p_animal EIG(m_A, v) + (1 - p_animal) EIG(m_B, v)
        m_A = c (mu_animal + correction - implied),   m_B = c (vote_empty + correction - implied)

    Splitting E[KL] over the two branches is exact. Each branch uses the closed form of eq. (3).
    With gated fusion a background look is left out of eq. (1), so that branch adds nothing
    and EIG = p_animal EIG(m_A, v).
    """
    m_a = c[:, None] * (mu_animal + correction - implied)
    eig_a = p_animal * eig_closed_form(p, m_a, v)
    if gated:
        return eig_a
    m_b = c[:, None] * (vote_empty + correction - implied)
    return eig_a + (1 - p_animal) * eig_closed_form(p, m_b, v)


def best_pair(clip: Clip, model: Model, S: list[int], L: list[int], C: list[int]):
    """Choose two looks at once, the pair with the largest expected information.

    Adding a block B = {i, j} works like Prop. 4.1 with a 2 x 2 matrix (see eyes/pairs.py):
        g_B   = Sig_B^{-1} (1 - a_B^T 1),   Delta_B = g_B^T (l_B - a_B^T l_S)
    Before the looks, eq. (2) and Prop. 5.1 give l_B ~ N(mu_B, P_BB), with P the prediction
    error covariance (per-crop variances on the diagonal, correlations from R). So
        m_B = g_B^T (mu_B - a_B^T l_S),   v_B = g_B^T P_BB g_B
    With the two branches of eig_mix, each look shows the animal (probability p_animal) or
    adds nothing (gated out, or weighted down to about 0 by extra_noise). Then
        EIG(B) = pa_i pa_j EIG(both) + pa_i (1 - pa_j) EIG(i) + (1 - pa_i) pa_j EIG(j)
    with every EIG from eq. (3). Returns (i, j, EIG of the best pair).
    """
    R = model.R(clip.T)
    K = clip.votes.shape[-1]
    votes = clip.votes.reshape(-1, K)
    mu = clip.mu.reshape(-1, K)
    R_SS = observed_R(clip, model, S)
    R_SC = R[np.ix_(S, C)]
    R_CC = R[np.ix_(C, C)]
    p = softmax(scores(votes[S], R_SS, model.log_prior, model.ridge))

    a = np.linalg.solve(R_SS + model.ridge * np.eye(len(S)), R_SC)        # (|S|, |C|)
    M = R_CC - R_SC.T @ a                     # Schur complements for every pair of candidates
    u = 1.0 - a.sum(axis=0)
    implied = a.T @ votes[S]

    sd_C = np.sqrt(crop_sigma2(clip, C)) if clip.sigma2_crop is not None else np.full(len(C), np.sqrt(model.sigma2))
    P_CC = R_CC * np.outer(sd_C, sd_C)        # prediction error covariance of the candidates
    mu_c = mu[C]
    if L:                                     # Prop. 5.1 on the looks taken, with full covariance
        sd_L = np.sqrt(crop_sigma2(clip, L)) if clip.sigma2_crop is not None else np.full(len(L), np.sqrt(model.sigma2))
        P_LL = observed_R(clip, model, L) * np.outer(sd_L, sd_L)
        P_LC = R[np.ix_(L, C)] * np.outer(sd_L, sd_C)
        b = np.linalg.solve(P_LL + model.ridge * np.eye(len(L)), P_LC)
        mu_c = mu_c + b.T @ (votes[L] - mu[L])
        P_CC = P_CC - P_LC.T @ b
    if clip.p_animal is not None:
        fk = np.asarray(C)
        pa = clip.p_animal[fk // N_POS, fk % N_POS - 1]
        e = clip.mu_animal[fk // N_POS, fk % N_POS - 1] + (mu_c - mu[C]) - implied
    else:
        pa = np.ones(len(C))
        e = mu_c - implied

    i, j = np.triu_indices(len(C), k=1)
    d_i, d_j, off = M[i, i] + model.ridge, M[j, j] + model.ridge, M[i, j]
    det = np.clip(d_i * d_j - off ** 2, 1e-12, None)
    g_i = (d_j * u[i] - off * u[j]) / det
    g_j = (d_i * u[j] - off * u[i]) / det
    m_both = g_i[:, None] * e[i] + g_j[:, None] * e[j]
    v_both = g_i ** 2 * P_CC[i, i] + 2 * g_i * g_j * P_CC[i, j] + g_j ** 2 * P_CC[j, j]
    value = pa[i] * pa[j] * eig_closed_form(p, m_both, v_both)
    if clip.p_animal is not None:
        c1 = u / (np.diag(M) + model.ridge)                                # c_j of Prop. 4.1
        one = eig_closed_form(p, c1[:, None] * e, c1 ** 2 * np.diag(P_CC))
        value = value + pa[i] * (1 - pa[j]) * one[i] + (1 - pa[i]) * pa[j] * one[j]
    best = int(np.argmax(value))
    return C[i[best]], C[j[best]], float(value[best])


def run(clip: Clip, model: Model, rule: str = "eig", budget: int = 2, eps: float = 0.0,
        n_mc: int = 64, rng: np.random.Generator | None = None, record_first: bool = False) -> Outcome:
    """Glance at every frame, then take up to `budget` looks chosen by `rule`.

    rule is one of
        "eig"         closed-form EIG, eq. (3) (the eyes)
        "eig_mix"     EIG with an animal / background branch per look (needs clip.p_animal)
        "eig_mc"      Monte Carlo EIG with exact KL
        "random"      uniformly random looks (B2)
        "score:NAME"  highest clip.look_scores[NAME] (B3 attention, B4 motion)
        "all"         every look in every frame (the All-9 reference)
        "eig_pair", "eig_mix_pair"
                      the first two looks are chosen together (best_pair), any further
                      looks one at a time with "eig" or "eig_mix"
    """
    rng = rng or np.random.default_rng(0)
    T = clip.T
    S = glance_indices(T)              # observations in eq. (1)
    L: list[int] = []                  # every look taken (each costs a pass)
    L_in: list[int] = []               # looks taken that enter eq. (1)
    best_eig: list[float] = []
    stopped = False
    first = None

    if rule == "all":
        L = look_indices(T)
        L_in = [i for i in L if enters(clip, i)]
        S = S + L_in
        budget = 0

    pair = rule.endswith("_pair")
    if pair:
        rule = rule[: -len("_pair")]
        if budget >= 2:                       # the first two looks, chosen together
            i, j, value = best_pair(clip, model, S, L_in, look_indices(T))
            best_eig.append(value)
            if value < eps:
                stopped = True
                budget = 0
            for b in (i, j):
                if budget:
                    L.append(b)
                    if enters(clip, b):
                        L_in.append(b)
                        S.append(b)

    for step in range(len(L), budget):
        C = [i for i in look_indices(T) if i not in L]
        if not C:
            break
        if rule in ("eig", "eig_mc", "eig_mix") or (record_first and step == 0):
            s, m, v, shift, (c, implied, corr) = candidate_terms(clip, model, S, L_in, C, parts=True)
            p = softmax(s)
        if rule == "eig":
            value = eig_closed_form(p, m, v)
        elif rule == "eig_mix":
            fk = [(i // N_POS, i % N_POS - 1) for i in C]
            pa = np.array([clip.p_animal[f, k] for f, k in fk])
            mu_a = np.stack([clip.mu_animal[f, k] for f, k in fk])
            value = eig_mixture(p, c, implied, corr, v, pa, mu_a, gated=clip.gate is not None or model.kappa > 0,
                                vote_empty=0.0 if clip.vote_empty is None else clip.vote_empty)
        elif rule == "eig_mc":
            value, _ = eig_monte_carlo(s, m, v, n_mc, rng)
        elif rule == "random":
            value = rng.random(len(C))
        elif rule.startswith("score:"):
            table = clip.look_scores[rule.split(":", 1)[1]]                  # (T, 9)
            value = np.array([table[i // N_POS, i % N_POS - 1] for i in C], dtype=float)
        else:
            raise ValueError(f"unknown rule {rule!r}")

        if record_first and step == 0:
            p_new = softmax(s[None, :] + shift)
            first = dict(
                candidates=list(C), value=np.asarray(value, dtype=float).copy(),
                closed=eig_closed_form(p, m, v),
                mc=eig_monte_carlo(s, m, v, n_mc, rng)[0],
                realised_kl=kl(p_new, p[None, :]),
                realised_true_gain=(np.log(p_new[:, clip.label] + 1e-12) - np.log(p[clip.label] + 1e-12))
                if clip.label >= 0 else None,
            )

        best = int(np.argmax(value))
        if rule in ("eig", "eig_mc", "eig_mix"):
            best_eig.append(float(value[best]))
            if value[best] < eps:
                stopped = True
                break
        else:
            best_eig.append(float("nan"))
        L.append(C[best])
        if enters(clip, C[best]):
            L_in.append(C[best])
            S.append(C[best])

    K = clip.votes.shape[-1]
    votes = clip.votes.reshape(-1, K)
    p = softmax(scores(votes[S], observed_R(clip, model, S), model.log_prior, model.ridge))
    looks = [(i // N_POS, i % N_POS) for i in L]
    return Outcome(int(np.argmax(p)), p, looks, T + len(L), best_eig, stopped, first)
