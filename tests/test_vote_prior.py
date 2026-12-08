"""The vote of a temperature-scaled head divides by pi^(1/T) (eyes.belief.tempered_prior)."""
import numpy as np

from eyes.belief import softmax, tempered_prior


def test_tempered_prior_is_pi_at_T1():
    log_pi = np.log(np.array([0.7, 0.2, 0.1]))
    assert np.allclose(tempered_prior(log_pi, 1.0), log_pi)


def test_vote_leaves_only_the_evidence():
    """With logits log p(f|y) + log pi(y), the tempered vote does not depend on pi, the untempered one does."""
    rng = np.random.default_rng(0)
    loglik = rng.normal(size=4)
    for T in (1.5, 4.0):
        votes = []
        for pi in (np.array([0.97, 0.01, 0.01, 0.01]), np.full(4, 0.25)):
            log_q = np.log(softmax((loglik + np.log(pi)) / T))
            v = log_q - tempered_prior(np.log(pi), T)
            votes.append(v - v.mean())
        assert np.allclose(votes[0], votes[1])
        assert np.allclose(votes[0], (loglik - loglik.mean()) / T)
