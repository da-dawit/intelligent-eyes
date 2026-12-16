"""Checks of eqs. (1) to (3) of the report and the guarantees derived in its appendix against the code,
plus a few fitting helpers."""
import numpy as np
import pytest

from eyes.belief import add_one_look_terms, posterior, scores, softmax
from eyes.correlation import (ar1_effective_frames, class_conditional_residuals, clip_correlation,
                              effective_count, evidence_weights, fit_A, fit_rho, frame_correlation, shrink)
from eyes.eig import eig_closed_form, eig_monte_carlo, fisher, kl, trace_fisher, var_under_p
from eyes.geometry import N_POS, overlap_correlation, token_masks
from eyes.predictor import condition_on_looks, fit_ridge

rng = np.random.default_rng(0)


# eq. (1)

def test_two_votes_weight_one_over_one_plus_r():
    """Eq. (1) with two votes of correlation r: w = 1/(1+r) each, n_eff = 2/(1+r)."""
    for r in (0.0, 0.3, 0.9):
        R = np.array([[1, r], [r, 1]])
        np.testing.assert_allclose(evidence_weights(R, ridge=0), [1 / (1 + r)] * 2)
        assert effective_count(R, ridge=0) == pytest.approx(2 / (1 + r))


@pytest.mark.parametrize("T,rho", [(1, 0.5), (2, 0.3), (5, 0.5), (10, 0.9), (7, 0.0)])
def test_ar1_effective_frames(T, rho):
    """Appendix A: T glances count as (T - (T-2) rho) / (1 + rho) frames."""
    assert effective_count(frame_correlation(T, rho), ridge=0) == pytest.approx(ar1_effective_frames(T, rho))


def test_ten_still_frames_count_as_one_and_a_half():
    assert ar1_effective_frames(10, 0.9) == pytest.approx(1.47, abs=0.01)


def test_repeat_cannot_change_the_answer():
    """Feeding an observation twice leaves the belief unchanged (isolation test)."""
    T, K = 3, 6
    R = clip_correlation(T, overlap_correlation(), 0.7)
    votes = rng.normal(size=(T * N_POS, K))
    log_prior = np.log(np.full(K, 1 / K))
    S = [0, 3, 10, 14, 20]
    p = posterior(votes[S], R[np.ix_(S, S)], log_prior)
    i = 3                                              # feed observation 3 again
    S2 = S + [i]
    R2 = R[np.ix_(S2, S2)]
    p2 = posterior(votes[S2], R2, log_prior, ridge=1e-9)
    np.testing.assert_allclose(p, p2, atol=1e-5)


def test_overlap_table_is_a_correlation_matrix():
    A = overlap_correlation()
    np.testing.assert_allclose(np.diag(A), 1)
    assert np.linalg.eigvalsh(A).min() > -1e-12
    assert A[0, 1] == pytest.approx(0.5)               # glance vs crop
    assert A[1, 2] == pytest.approx(0.5)               # side neighbours
    assert A[1, 5] == pytest.approx(0.25)              # diagonal neighbours
    assert A[1, 3] == pytest.approx(0.0)               # two apart


def test_overlap_table_is_singular_because_corners_tile_the_frame():
    """Found on synthetic data before the real runs. The 4 corner crops tile the frame, so the
    glance is a linear combination of them and A has a zero eigenvalue. Then w = A^{-1} 1 ignores
    the centre crop. Shrinking A toward I (correlation.shrink) makes it well conditioned and
    gives the centre crop its weight back."""
    A = overlap_correlation()
    assert np.linalg.eigvalsh(A).min() < 1e-10
    w = evidence_weights(A[1:, 1:], ridge=0).reshape(3, 3)
    np.testing.assert_allclose(w, [[1, 0, 1], [0, 0, 0], [1, 0, 1]], atol=1e-8)
    assert np.linalg.cond(shrink(A, 0.3)) < 10
    assert evidence_weights(shrink(A, 0.4), ridge=0)[5] > 0          # centre crop counts again
    assert np.all(evidence_weights(shrink(A, 0.7), ridge=0) > 0)


def test_token_masks_cover_half_the_side():
    for grid in (14, 16):
        m = token_masks(grid)
        assert m.shape == (9, grid, grid)
        assert all(abs(mk.sum() - grid * grid / 4) <= 2 * grid for mk in m)


def test_fit_recovers_known_A_and_rho():
    """Fitting R: residuals generated with R = T_rho (x) A give back A and rho."""
    A_true, rho_true, K, T = overlap_correlation(), 0.7, 5, 6
    R = clip_correlation(T, A_true, rho_true)
    Lc = np.linalg.cholesky(R + 1e-9 * np.eye(len(R)))
    resid, clip_ids, frame_idx = [], [], []
    for c in range(1500):
        e = (Lc @ rng.standard_normal((T * N_POS, K))).reshape(T, N_POS, K)
        resid.append(e)
        clip_ids += [c] * T
        frame_idx += list(range(T))
    resid = np.concatenate(resid)
    resid = resid - resid.mean(axis=2, keepdims=True)
    A_hat = fit_A(resid)
    rho_hat, _ = fit_rho(resid, np.array(clip_ids), np.array(frame_idx))
    np.testing.assert_allclose(A_hat, A_true, atol=0.05)
    assert rho_hat == pytest.approx(rho_true, abs=0.05)


def test_class_conditional_residuals_remove_species_means():
    votes = rng.normal(size=(200, N_POS, 4)) + np.arange(4)
    labels = rng.integers(0, 3, size=200)
    r = class_conditional_residuals(votes, labels, 3)
    for c in range(3):
        np.testing.assert_allclose(r[labels == c].mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(r.sum(axis=2), 0, atol=1e-10)


# adding one look

def test_block_inverse_update_matches_recomputation():
    """Appendix B: a look adds only what S did not predict, E_{S+j} - E_S = c_j (l_j - R_jS R_SS^{-1} l_S)."""
    T, K = 3, 4
    R = clip_correlation(T, overlap_correlation(), 0.6)
    votes = rng.normal(size=(T * N_POS, K))
    S, C = [0, 10, 20, 4], [1, 5, 13, 27]
    a, s, c = add_one_look_terms(R[np.ix_(S, S)], R[np.ix_(S, C)], ridge=0)
    zero = np.zeros(K)
    E_S = scores(votes[S], R[np.ix_(S, S)], zero, ridge=0)
    for n, j in enumerate(C):
        Sj = S + [j]
        E_Sj = scores(votes[Sj], R[np.ix_(Sj, Sj)], zero, ridge=0)
        np.testing.assert_allclose(E_Sj - E_S, c[n] * (votes[j] - a[:, n] @ votes[S]), atol=1e-10)


def test_one_earlier_look_gives_c_one_over_one_plus_r():
    """One earlier look with correlation r gives c = 1/(1+r)."""
    r = 0.9
    _, s, c = add_one_look_terms(np.array([[1.0]]), np.array([[r]]), ridge=0)
    assert c[0] == pytest.approx(1 / (1 + r))
    assert s[0] == pytest.approx(1 - r ** 2)


def test_weights_give_the_best_linear_unbiased_estimate():
    """Appendix A: w / n_eff is the BLUE of a common mean, with variance sigma2 / n_eff, below any other unbiased weights."""
    R = clip_correlation(3, shrink(overlap_correlation(), 0.3), 0.7)
    S = [0, 1, 4, 10, 11, 20, 25]
    R_S, sigma2, mean = R[np.ix_(S, S)], 0.8, 1.5
    w = evidence_weights(R_S, ridge=0)
    n_eff = effective_count(R_S, ridge=0)
    draws = mean + rng.multivariate_normal(np.zeros(len(S)), sigma2 * R_S, size=200_000)
    est = draws @ w / n_eff
    assert est.mean() == pytest.approx(mean, abs=0.01)
    assert est.var() == pytest.approx(sigma2 / n_eff, rel=0.02)
    for _ in range(20):                          # other weights that sum to 1 do worse
        u = w / n_eff + 0.1 * rng.normal(size=len(S))
        u += (1 - u.sum()) / len(S)
        assert sigma2 * u @ R_S @ u >= sigma2 / n_eff - 1e-12


def test_more_looks_never_lower_n_eff_or_raise_a_variance():
    """Adding an observation never lowers n_eff, and conditioning never raises a variance."""
    R = clip_correlation(4, shrink(overlap_correlation(), 0.3), 0.8)
    order = rng.permutation(len(R))[:25]
    n = [effective_count(R[np.ix_(order[:i], order[:i])], ridge=0) for i in range(1, 26)]
    assert np.all(np.diff(n) >= -1e-9)
    L, C, sigma2, K = list(order[:6]), list(order[6:]), 0.7, 3
    _, var_c = condition_on_looks(np.zeros((len(C), K)), sigma2, R[np.ix_(L, C)], R[np.ix_(L, L)],
                                  rng.normal(size=(len(L), K)), np.zeros((len(L), K)), ridge=0)
    assert np.all(var_c <= sigma2 + 1e-12)
    assert np.all(var_c >= -1e-12)


# eq. (2)

def test_conditioning_matches_empirical_regression():
    """The Gaussian conditional of Appendix B, checked by sampling: E[l_j | l_L] and Var[l_j | l_L]."""
    R = clip_correlation(2, overlap_correlation(), 0.8)
    L, j, sigma2 = [1, 2, 11], 5, 0.7
    idx = L + [j]
    Sig = sigma2 * R[np.ix_(idx, idx)]
    draws = rng.multivariate_normal(np.zeros(len(idx)), Sig, size=200_000)
    X, y = draws[:, :-1], draws[:, -1]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid_var = np.var(y - X @ beta)
    l_L = np.array([[0.3], [-1.0], [0.5]])
    mu_c, var_c = condition_on_looks(np.zeros((1, 1)), sigma2, R[np.ix_(L, [j])], R[np.ix_(L, L)],
                                     l_L, np.zeros((3, 1)), ridge=0)
    assert mu_c[0, 0] == pytest.approx(beta @ l_L[:, 0], abs=0.02)
    assert var_c[0] == pytest.approx(resid_var, rel=0.02)


def test_ridge_recovers_a_linear_map():
    X = rng.normal(size=(3000, 6))
    W = rng.normal(size=(6, 4))
    Y = X @ W + 0.1 * rng.normal(size=(3000, 4))
    pred = fit_ridge(X, Y, groups=np.arange(3000) % 30, lambdas=(1e-6, 1e-3, 1.0))
    np.testing.assert_allclose(pred.predict(X), X @ W, atol=0.05)
    assert pred.sigma2 == pytest.approx(0.01, rel=0.2)


# eq. (3)

def test_softmax_curvature_and_variance_identity():
    """F 1 = 0, F >= 0, tr F = 1 - sum p^2, and Delta^T F Delta = Var_{y~p}[Delta(y)] (Appendix C)."""
    p = softmax(rng.normal(size=7))
    F = fisher(p)
    D = rng.normal(size=(5, 7))
    np.testing.assert_allclose(np.einsum("ck,kl,cl->c", D, F, D), var_under_p(p, D), atol=1e-12)
    np.testing.assert_allclose(F @ np.ones(7), 0, atol=1e-12)
    assert np.trace(F) == pytest.approx(trace_fisher(p))
    assert np.linalg.eigvalsh(F).min() > -1e-12


def test_kl_is_quadratic_for_small_shifts():
    """Appendix C: KL(softmax(s + t D) || softmax(s)) / t^2 -> 1/2 D^T F D."""
    s, D = rng.normal(size=6), rng.normal(size=6)
    p = softmax(s)
    target = 0.5 * var_under_p(p, D[None])[0]
    for t in (1e-2, 1e-3):
        assert kl(softmax(s + t * D), p) / t ** 2 == pytest.approx(target, rel=5 * t)


def test_two_species_worked_example():
    """Proposal Step 3 example: p = 0.5, Delta mu = 2, sigma = 0.5 -> 1/2 * 0.25 * (4 + 0.5) = 0.5625 nats.

    Two species: m^T F m = p(1-p)(m_1 - m_2)^2 and tr F = 2 p (1-p).
    """
    p = np.array([0.5, 0.5])
    m = np.array([[1.0, -1.0]])                 # m_1 - m_2 = 2
    v = np.array([0.5 ** 2])
    assert eig_closed_form(p, m, v)[0] == pytest.approx(0.5625)
    assert eig_closed_form(p, m, v)[0] < np.log(2)


def test_closed_form_converges_to_monte_carlo_as_shifts_shrink():
    """Eq. (3) is second order, so its relative error should fall about in proportion to the shift."""
    s = rng.normal(size=8)
    m0 = rng.normal(size=(6, 8))
    errors = []
    for scale in (0.4, 0.1, 0.025):
        m, v = scale * m0, np.full(6, 0.5 * scale ** 2)
        closed = eig_closed_form(softmax(s), m, v, cap=False)
        mc, _ = eig_monte_carlo(s, m, v, n_samples=40_000, rng=np.random.default_rng(1))
        errors.append(np.max(np.abs(closed - mc) / mc))
    assert errors[2] < 0.03
    assert errors[2] < errors[1] < errors[0]


def test_repeated_look_keeps_five_percent_of_surprise():
    """Example in Step 3: r = 0.9 -> c = 0.53, 19% variance left, ~5% of the surprise term."""
    r = 0.9
    c = 1 / (1 + r)
    assert c ** 2 * (1 - r ** 2) == pytest.approx(0.05, abs=0.003)


def test_eig_vanishes_as_belief_becomes_sure():
    """Appendix C: EIG <= (1 - p_max)(|m|^2 + v), so EIG goes to 0 as the belief becomes sure."""
    m, v = rng.normal(size=(4, 5)), np.ones(4)
    for sharp in (1, 5, 20):
        p = softmax(np.array([sharp, 0, 0, 0, 0.0]))
        eig = eig_closed_form(p, m, v, cap=False)
        bound = (1 - p.max()) * (np.sum(m ** 2, axis=1) + v)
        assert np.all(eig <= bound + 1e-12)


def test_masked_fit_matches_unmasked_when_nothing_is_masked():
    from eyes.correlation import fit_A, fit_rho
    rng = np.random.default_rng(0)
    resid = rng.normal(size=(400, 10, 6))
    clips, fidx = np.repeat(np.arange(100), 4), np.tile(np.arange(4), 100)
    full = np.ones((400, 10), bool)
    np.testing.assert_allclose(fit_A(resid, full), fit_A(resid), atol=1e-10)
    assert abs(fit_rho(resid, clips, fidx, mask=full)[0] - fit_rho(resid, clips, fidx)[0]) < 1e-9


def test_masked_fit_ignores_what_is_left_out():
    """Garbage in masked-out entries must not change the fitted A."""
    from eyes.correlation import fit_A
    rng = np.random.default_rng(1)
    resid = rng.normal(size=(500, 10, 5))
    mask = rng.random((500, 10)) > 0.3
    mask[:, 0] = True
    dirty = resid.copy()
    dirty[~mask] = 1e3 * rng.normal(size=((~mask).sum(), 5))
    np.testing.assert_allclose(fit_A(dirty * mask[..., None], mask), fit_A(resid * mask[..., None], mask), atol=1e-10)


def test_shared_crop_error_levels_off_the_crop_weights():
    """R = I + tau 1_c 1_c^T (one frame): each of the 9 crops gets weight 1/(1 + 9 tau), so the
    crops together count 9/(1 + 9 tau) < 1/tau, while the glance keeps weight 1."""
    from eyes.correlation import clip_correlation, evidence_weights
    A = np.eye(N_POS)
    np.testing.assert_allclose(clip_correlation(3, A, 0.5, 0.0), np.kron(frame_correlation(3, 0.5), A))
    tau = 0.5
    w = evidence_weights(clip_correlation(1, A, 0.0, tau), ridge=0.0)
    np.testing.assert_allclose(w[0], 1.0, atol=1e-12)
    np.testing.assert_allclose(w[1:], 1 / (1 + 9 * tau), atol=1e-12)
    assert w[1:].sum() < 1 / tau


def test_block_inverse_with_shared_crop_error_matches_recomputation():
    """The one-look update with R_jj = 1 + tau: the predicted shift equals recomputing eq. (1)."""
    from eyes.controller import Clip, Model, candidate_terms, glance_indices, look_indices
    rng = np.random.default_rng(3)
    T, K = 3, 5
    A = shrink(overlap_correlation(), 0.4)
    model = Model(A, 0.6, np.log(np.full(K, 1 / K)), 1.0, ridge=0.0, tau=0.3)
    clip = Clip(votes=rng.normal(size=(T, N_POS, K)), mu=np.zeros((T, N_POS, K)))
    S = glance_indices(T) + [12]
    C = [i for i in look_indices(T) if i not in S]
    s, _, _, shift = candidate_terms(clip, model, S, [12], C)
    R, votes = model.R(T), clip.votes.reshape(-1, K)
    for n, j in enumerate(C[:6]):
        B = S + [j]
        direct = scores(votes[B], R[np.ix_(B, B)], model.log_prior, ridge=0.0) - s
        np.testing.assert_allclose(shift[n], direct, atol=1e-8)
