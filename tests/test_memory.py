"""Checks of the visit memory (eyes/memory.py)."""
import dataclasses

import numpy as np
import pytest

from eyes.belief import softmax
from eyes.controller import Model, run
from eyes.geometry import overlap_correlation
from eyes.correlation import shrink
from eyes.memory import VisitCurve, VisitMemory, fit_visit_curve, run_camera
from eyes.synthetic import make_clips

LP = np.log(np.array([0.5, 0.3, 0.2]))
CURVE = VisitCurve(v0=0.9, tau=1.0, k=1.0, r_inf=0.25)


def test_first_clip_and_a_long_gap_start_from_the_training_prior():
    m = VisitMemory(LP, CURVE, gamma=1.0)
    assert np.allclose(m.prior(0.0), LP)
    m.update(np.array([0.0, 0.0, 1.0]), LP, end=0.0)
    assert np.allclose(m.prior(1000.0), LP)


def test_prior_is_the_filter_prediction():
    m = VisitMemory(LP, CURVE, gamma=1.0)
    p = np.array([0.1, 0.1, 0.8])
    m.update(p, LP, end=2.0)
    v = 0.9 * np.exp(-0.5)
    assert np.allclose(np.exp(m.prior(2.5)), v * p + (1 - v) * np.exp(LP))


def test_two_clips_of_one_visit_add_their_evidence():
    """With v = 1 and gamma = 1 the filter is Bayes' rule on both clips together."""
    e1, e2 = np.array([0.2, 1.0, -0.5]), np.array([0.4, 0.9, 0.1])
    m = VisitMemory(LP, VisitCurve(1.0, 1e9, 1.0, 0.0), gamma=1.0)
    m.update(softmax(LP + e1), LP, end=0.0)
    assert np.allclose(softmax(m.prior(0.1) + e2), softmax(LP + e1 + e2))


def test_gamma_softens_what_is_remembered():
    e = np.array([0.0, 3.0, 0.0])
    soft, full = VisitMemory(LP, CURVE, 0.5), VisitMemory(LP, CURVE, 1.0)
    for m in (soft, full):
        m.update(softmax(LP + e), LP, end=0.0)
    assert np.allclose(soft.p, softmax(LP + 0.5 * e)) and soft.p[1] < full.p[1]


def test_the_curve_is_recovered_from_simulated_visits():
    rng = np.random.default_rng(0)
    gap = np.exp(rng.uniform(np.log(0.002), np.log(200), 20000))
    true = VisitCurve(v0=0.98, tau=1.0, k=0.9, r_inf=0.25)
    fit = fit_visit_curve(rng.random(len(gap)) < true.same_species(gap), gap)
    g = np.array([0.01, 0.1, 1.0, 5.0, 100.0])
    assert np.abs(fit.same_species(g) - true.same_species(g)).max() < 0.03
    assert np.abs(fit.visit(g) - true.visit(g)).max() < 0.04


def test_without_visits_the_camera_run_is_the_plain_run():
    clips, log_prior = make_clips(6, rho=0.8, A=overlap_correlation(), seed=3)
    model = Model(shrink(overlap_correlation(), 0.4), 0.8, log_prior, 1.0)
    clips = [dataclasses.replace(c, start=float(i), end=i + 0.1, clip_id=str(i)) for i, c in enumerate(clips)]
    out = run_camera(clips, model, VisitCurve(0.0, 1.0, 1.0, 0.3), 1.0, "eig", 2)
    for c, o in out:
        assert np.allclose(o.p, run(c, model, "eig", budget=2).p)


def test_clips_are_taken_in_the_order_they_end():
    clips, log_prior = make_clips(3, rho=0.8, A=overlap_correlation(), seed=4)
    model = Model(shrink(overlap_correlation(), 0.4), 0.8, log_prior, 1.0)
    t = [(0.0, 5.0), (1.0, 2.0), (3.0, 4.0)]           # the first clip starts first and ends last
    clips = [dataclasses.replace(c, start=a, end=b, clip_id=str(i)) for i, (c, (a, b)) in enumerate(zip(clips, t))]
    assert [c.clip_id for c, _ in run_camera(clips, model, CURVE, 1.0, "eig", 1)] == ["1", "2", "0"]


def test_visit_probability_falls_with_the_gap():
    v = CURVE.visit(np.array([0.0, 0.5, 1.0, 10.0]))
    assert v[0] == pytest.approx(0.9) and np.all(np.diff(v) < 0)


def test_output_temperature_undoes_overconfidence():
    from eyes.fit import output_temperature, soften
    rng = np.random.default_rng(0)
    s = rng.normal(size=(4000, 5)) * 1.5
    p = softmax(s)
    y = np.array([rng.choice(5, p=q) for q in p])
    too_sure = softmax(2.5 * s)                        # the same beliefs, but 2.5 times too sure
    T = output_temperature(too_sure, y)
    assert abs(T - 2.5) < 0.25
    assert np.abs(soften(too_sure, 2.5) - p).max() < 1e-9 and (soften(too_sure, T).argmax(1) == p.argmax(1)).all()
