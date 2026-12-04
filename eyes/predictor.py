"""Predict a look before paying for it (proposal eq. 2, derivations Sec. 5).

The prior prediction is a ridge regression (least squares)
    mu_j = W [u_bar_fk ; g_f] + b
where u_bar_fk is the mean of the glance's patch tokens inside crop k (a cheap
low-resolution preview) and g_f is frame f's glance feature.

Once real looks L are taken, the other predictions are corrected by Gaussian
conditioning (Prop. 5.1)
    mu_{j|L}     = mu_j + R_jL R_LL^{-1} (l_L - mu_L)
    sigma2_{j|L} = sigma2 * (1 - R_jL R_LL^{-1} R_Lj)

Only the looks are conditioned on. The predictor already takes the glance as input, so
conditioning on the glances again would count them twice.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RidgePredictor:
    x_mean: np.ndarray        # (D,)
    x_scale: np.ndarray       # (D,)
    y_mean: np.ndarray        # (K,)
    W: np.ndarray             # (D, K)
    lam: float                # chosen ridge strength
    sigma2: float             # held-out error variance per species component
    cv_mse: dict              # lambda -> cross-validated error, for the record

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.x_mean) / self.x_scale
        return Z @ self.W + self.y_mean


def _centred_mse(resid: np.ndarray) -> float:
    """Mean squared residual per species component after centring across species.

    Only differences between species change the belief (F 1 = 0), so the part of
    the error shared by all species is not counted.
    """
    r = resid - resid.mean(axis=-1, keepdims=True)
    K = r.shape[-1]
    return float(np.sum(r ** 2) / (r.shape[0] * (K - 1)))


def fit_ridge(X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
              lambdas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0), n_folds: int = 5,
              seed: int = 0) -> RidgePredictor:
    """Fit W = (Z^T Z + lam N I)^{-1} Z^T Y on standardised inputs Z.

    lam is chosen by grouped K-fold cross-validation. The groups are cameras, so the error
    is measured on unseen cameras. sigma2 is the cross-validated error at that lam.
    One eigendecomposition of Z^T Z per fold covers every lam.
    """
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    fold_of_group = {g: i % n_folds for i, g in enumerate(uniq)}
    fold = np.array([fold_of_group[g] for g in groups])

    sse = {lam: 0.0 for lam in lambdas}
    count = 0
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        if te.sum() == 0 or tr.sum() == 0:
            continue
        mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-6
        my = Y[tr].mean(0)
        Ztr, Zte = (X[tr] - mx) / sx, (X[te] - mx) / sx
        G = Ztr.T @ Ztr
        B = Ztr.T @ (Y[tr] - my)
        evals, Q = np.linalg.eigh(G)
        QtB = Q.T @ B
        n = tr.sum()
        for lam in lambdas:
            W = Q @ (QtB / (evals + lam * n)[:, None])
            resid = Y[te] - (Zte @ W + my)
            r = resid - resid.mean(axis=1, keepdims=True)
            sse[lam] += float(np.sum(r ** 2))
        count += te.sum()

    K = Y.shape[1]
    cv_mse = {lam: sse[lam] / (count * (K - 1)) for lam in lambdas}
    best = min(cv_mse, key=cv_mse.get)

    mx, sx, my = X.mean(0), X.std(0) + 1e-6, Y.mean(0)
    Z = (X - mx) / sx
    W = np.linalg.solve(Z.T @ Z + best * len(Z) * np.eye(Z.shape[1]), Z.T @ (Y - my))
    return RidgePredictor(mx, sx, my, W, best, cv_mse[best], cv_mse)


def out_of_fold(X: np.ndarray, Y: np.ndarray, groups: np.ndarray, lam: float, n_folds: int = 5,
                seed: int = 0) -> np.ndarray:
    """Predictions for every row from a ridge fit that never saw that row's group.

    Used for the held-out clips that choose eps, so their predictions are as honest as
    the test clips'.
    """
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    fold_of_group = {g: i % n_folds for i, g in enumerate(uniq)}
    fold = np.array([fold_of_group[g] for g in groups])
    out = np.zeros_like(Y)
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        if te.sum() == 0:
            continue
        mx, sx, my = X[tr].mean(0), X[tr].std(0) + 1e-6, Y[tr].mean(0)
        Z = (X[tr] - mx) / sx
        W = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ (Y[tr] - my))
        out[te] = ((X[te] - mx) / sx) @ W + my
    return out


def condition_on_looks(mu_C: np.ndarray, sigma2: float, R_LC: np.ndarray, R_LL: np.ndarray,
                       votes_L: np.ndarray, mu_L: np.ndarray, ridge: float = 1e-6):
    """Gaussian conditioning of candidate predictions on the looks taken (Prop. 5.1).

    mu_C           (C, K) prior predictions for the candidates
    R_LC           (|L|, C) correlations between taken looks and candidates
    R_LL           (|L|, |L|)
    votes_L, mu_L  (|L|, K) actual votes and prior predictions of the taken looks
    Returns mu_cond (C, K) and var_cond (C,).
    """
    if R_LL.shape[0] == 0:
        return mu_C, np.full(mu_C.shape[0], sigma2)
    b = np.linalg.solve(R_LL + ridge * np.eye(R_LL.shape[0]), R_LC)    # (|L|, C)
    mu_cond = mu_C + b.T @ (votes_L - mu_L)
    var_cond = sigma2 * np.clip(1.0 - np.sum(R_LC * b, axis=0), 0.0, None)
    return mu_cond, var_cond


def condition_on_looks_het(mu_C: np.ndarray, s2_C: np.ndarray, s2_L: np.ndarray, R_LC: np.ndarray,
                           R_LL: np.ndarray, votes_L: np.ndarray, mu_L: np.ndarray, ridge: float = 1e-6):
    """Prop. 5.1 when every crop has its own prediction error variance.

    The prediction errors have covariance P = D R D with D = diag(sqrt(s2)), so
        mu_{C|L}  = mu_C + P_CL P_LL^{-1} (l_L - mu_L)
        var_{C|L} = s2_C - diag(P_CL P_LL^{-1} P_LC)
    With all s2 equal this is condition_on_looks.
    """
    if R_LL.shape[0] == 0:
        return mu_C, np.asarray(s2_C, dtype=float).copy()
    sd_C, sd_L = np.sqrt(s2_C), np.sqrt(s2_L)
    P_LL = R_LL * np.outer(sd_L, sd_L)
    P_LC = R_LC * np.outer(sd_L, sd_C)
    b = np.linalg.solve(P_LL + ridge * np.eye(P_LL.shape[0]), P_LC)    # (|L|, C)
    mu_cond = mu_C + b.T @ (votes_L - mu_L)
    var_cond = np.clip(s2_C - np.sum(P_LC * b, axis=0), 0.0, None)
    return mu_cond, var_cond


@dataclass
class VariancePredictor:
    """Per-crop prediction error variance of eq. (2): s2_j = scale * exp(h(x_j)).

    h is a ridge regression of the log squared residual on the same inputs as eq. (2), so a
    crop whose vote is hard to guess from the glance gets a larger variance. scale makes the
    mean of s2 match the mean squared residual on held-out cameras.
    """
    ridge: RidgePredictor
    scale: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.scale * np.exp(self.ridge.predict(X)[:, 0])


def crop_error_variance(resid: np.ndarray) -> np.ndarray:
    """Per-row squared error after centring across species, as in _centred_mse."""
    r = resid - resid.mean(axis=-1, keepdims=True)
    return np.sum(r ** 2, axis=-1) / (r.shape[-1] - 1)


def fit_variance(X: np.ndarray, resid: np.ndarray, groups: np.ndarray, seed: int = 0):
    """Fit VariancePredictor on held-out residuals (out of fold). Returns it and the
    out-of-fold variances for the same rows."""
    e2 = crop_error_variance(resid)
    y = np.log(e2 + 1e-6)[:, None]
    lambdas = (1e-2, 1e-1, 1.0, 10.0, 100.0)
    cv = {lam: float(np.mean((out_of_fold(X, y, groups, lam, seed=seed) - y) ** 2)) for lam in lambdas}
    lam = min(cv, key=cv.get)
    X64 = X.astype(np.float64)
    mx, sx, my = X64.mean(0), X64.std(0) + 1e-6, y.mean(0)
    Z = (X64 - mx) / sx
    W = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ (y - my))
    reg = RidgePredictor(mx, sx, my, W, lam, cv[lam], cv)
    h_oof = out_of_fold(X, y, groups, lam, seed=seed)[:, 0]
    scale = float(e2.mean() / np.exp(h_oof).mean())
    return VariancePredictor(reg, scale), scale * np.exp(h_oof)
