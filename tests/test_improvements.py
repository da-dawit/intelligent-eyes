"""Checks of the three refinements made after the midpoint.

1. reliability in R: a taken crop gets extra independent noise that grows with its odds of showing background
2. a prediction error variance for each crop in eq. (2) and Prop. 5.1
3. choosing the first two looks together with the 2 x 2 block of Prop. 4.1
"""
import dataclasses

import numpy as np
import pytest

from eyes.belief import posterior
from eyes.controller import Model, best_pair, candidate_terms, glance_indices, look_indices, observed_R, run
from eyes.correlation import shrink
from eyes.fit import choose_shrinkage
from eyes.geometry import overlap_correlation
from eyes.pairs import all_pairs
from eyes.predictor import condition_on_looks, condition_on_looks_het, fit_variance
from eyes.synthetic import make_clips, predictor_sigma2


@pytest.fixture(scope="module")
def world():
    A, rho = overlap_correlation(), 0.8
    heldout, log_prior = make_clips(200, rho=rho, A=A, seed=1)
    test, _ = make_clips(50, rho=rho, A=A, seed=2)
    sigma2 = predictor_sigma2(heldout)
    lam, _ = choose_shrinkage(heldout, A, rho, log_prior, sigma2)
    return dict(test=test, model=Model(shrink(A, lam), rho, log_prior, sigma2))


def test_kappa_zero_changes_nothing(world):
    clip, model = world["test"][0], world["model"]
    T = clip.T
    q = np.full((T, 9), 0.9)
    scaled = dataclasses.replace(clip, q_empty=q)
    a = run(clip, model, "eig", budget=2)
    b = run(scaled, model, "eig", budget=2)           # kappa = 0, so q_empty is ignored
    assert a.looks == b.looks and np.allclose(a.p, b.p)


def test_a_sure_background_look_counts_as_nothing(world):
    """With q(empty) near 1 and a large kappa, adding the look leaves the belief as it was."""
    clip, model = world["test"][1], world["model"]
    K = clip.votes.shape[-1]
    votes = clip.votes.reshape(-1, K)
    S = glance_indices(clip.T)
    j = look_indices(clip.T)[3]
    q = np.full((clip.T, 9), 0.01)
    q[j // 10, j % 10 - 1] = 1 - 1e-4
    m = dataclasses.replace(model, kappa=1e3, _R_cache={})
    c = dataclasses.replace(clip, q_empty=q)
    p_glance = posterior(votes[S], observed_R(c, m, S), m.log_prior, m.ridge)
    p_with = posterior(votes[S + [j]], observed_R(c, m, S + [j]), m.log_prior, m.ridge)
    assert np.abs(p_with - p_glance).max() < 1e-2


def test_per_crop_variance_reduces_to_prop_5_1_when_equal():
    rng = np.random.default_rng(0)
    L, C, K = 3, 5, 4
    X = rng.standard_normal((L + C, L + C))
    R = X @ X.T / (L + C) + np.eye(L + C)
    d = 1 / np.sqrt(np.diag(R))
    R = R * np.outer(d, d)
    mu_C, votes_L, mu_L = rng.standard_normal((C, K)), rng.standard_normal((L, K)), rng.standard_normal((L, K))
    R_LC, R_LL = R[:L, L:], R[:L, :L]
    m1, v1 = condition_on_looks(mu_C, 0.7, R_LC, R_LL, votes_L, mu_L)
    m2, v2 = condition_on_looks_het(mu_C, np.full(C, 0.7), np.full(L, 0.7), R_LC, R_LL, votes_L, mu_L)
    assert np.allclose(m1, m2) and np.allclose(v1, v2)


def test_variance_predictor_finds_the_noisy_rows():
    rng = np.random.default_rng(0)
    n, K = 3000, 6
    X = rng.standard_normal((n, 4))
    sd = np.exp(0.8 * X[:, 0])                         # noise grows with the first input
    resid = rng.standard_normal((n, K)) * sd[:, None]
    groups = np.arange(n) % 20
    varp, s2 = fit_variance(X, resid, groups)
    assert np.corrcoef(np.log(s2), 1.6 * X[:, 0])[0, 1] > 0.8
    assert abs(s2.mean() / np.mean(sd ** 2) - 1) < 0.3


def test_pair_value_matches_the_pair_formula(world):
    """Without the two branches, best_pair scores pairs exactly like eyes/pairs.py (metric 4)."""
    for clip in world["test"][:5]:
        model = world["model"]
        P = all_pairs(clip, model)
        i, j, value = best_pair(clip, model, glance_indices(clip.T), [], look_indices(clip.T))
        assert value == pytest.approx(P["f"].max(), rel=1e-6)
        assert (i, j) == (int(P["i"][P["f"].argmax()]), int(P["j"][P["f"].argmax()]))


def test_pair_rule_takes_two_looks_and_counts_passes(world):
    for clip in world["test"][:10]:
        o = run(clip, world["model"], "eig_pair", budget=2)
        assert len(o.looks) == 2 and len(set(o.looks)) == 2 and o.passes == clip.T + 2
        o3 = run(clip, world["model"], "eig_pair", budget=3)
        assert len(o3.looks) == 3 and o3.looks[:2] == o.looks


def test_single_look_terms_unchanged_without_new_inputs(world):
    clip, model = world["test"][2], world["model"]
    S, C = glance_indices(clip.T), look_indices(clip.T)
    s1, m1, v1, _ = candidate_terms(clip, model, S, [], C)
    s2, m2, v2, _ = candidate_terms(dataclasses.replace(clip, q_empty=np.zeros((clip.T, 9))), model, S, [], C)
    assert np.allclose(m1, m2) and np.allclose(v1, v2) and np.allclose(s1, s2)
