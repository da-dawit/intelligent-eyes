"""Checks of the DDR crop vote (lesion_terms in eyes/boxes.py, docs/ddr_protocol.md)."""
import numpy as np
import pandas as pd
from PIL import Image

from eyes.belief import softmax
from eyes.boxes import lesion_labels, lesion_terms, mixture_votes
from eyes.controller import eig_mixture


def test_vote_is_bayes_rule_for_crops():
    """With a perfect classifier the vote equals log p(crop | grade) up to a constant."""
    rng = np.random.default_rng(0)
    K, n_types = 3, 6
    f = rng.dirichlet(np.ones(n_types), size=K + 1)               # p(crop type | lesion at grade y), last row: no lesion
    f[0] = 0                                                      # grade 0 has no lesion crops
    a = np.array([0.01, 0.3, 0.7])
    crop_y = np.repeat(np.arange(K + 1), [0, 400, 600, 3000])     # label mix of the classifier's training set
    joint = np.bincount(crop_y, minlength=K + 1) / len(crop_y)
    q = joint[:, None] * f
    q = (q / q.sum(0)).T                                          # q(s | type), the perfect classifier
    content = np.zeros((2000, 9), int)
    grade = np.repeat([1, 2], 1000)
    content[grade == 1] = rng.random((1000, 9)) < 0.3
    content[grade == 2] = rng.random((1000, 9)) < 0.7
    log_pi, log_beta = lesion_terms(content, grade, crop_y, K)
    v = mixture_votes(np.log(q + 1e-300), log_pi, log_beta)
    true = np.log(a[:, None] * f[:K] + (1 - a[:, None]) * f[K]).T
    d = (v - v.mean(1, keepdims=True)) - (true - true.mean(1, keepdims=True))
    assert np.abs(d[:, 1:] - d[:, 1:].mean(1, keepdims=True)).max() < 0.1 and np.abs(d).max() < 0.15


def test_equal_shares_give_the_iwildcam_vote():
    K = 3
    crop_y = np.repeat(np.arange(K + 1), [100, 100, 100, 300])    # half of the crops are empty
    content = np.tile([1, 0], (300, 5))[:, :9]
    content[:, 8] = -1
    log_pi, log_beta = lesion_terms(content, np.repeat([0, 1, 2], 100), crop_y, K, a0=0.5)
    q = np.random.default_rng(1).dirichlet(np.ones(K + 1), size=5)
    assert np.allclose(mixture_votes(np.log(q), log_pi, log_beta), mixture_votes(np.log(q), np.log(np.ones(K) / K)), atol=0.02)


def test_a_crop_without_a_lesion_speaks_for_a_healthy_eye():
    K = 5
    crop_y = np.repeat(np.arange(K + 1), [0, 50, 300, 50, 80, 3000])
    content = np.where(np.random.default_rng(0).random((400, 9)) < 0.6, 1, 0)
    log_pi, log_beta = lesion_terms(content, np.repeat([1, 2, 3, 4], 100), crop_y, K)
    v = mixture_votes(np.log(np.r_[np.full(K, 1e-6), 1 - K * 1e-6]), log_pi, log_beta)
    assert v.argmax() == 0 and v[0] > v[1:].max() + 0.5


def test_empty_branch_vote_counts_in_the_eig():
    p = softmax(np.zeros(3))
    c, z = np.ones(1), np.zeros((1, 3))
    args = (p, c, z, z, np.zeros(1), np.zeros(1), z)              # p_animal = 0, so only the empty branch is left
    assert eig_mixture(*args)[0] == 0 and eig_mixture(*args, vote_empty=np.array([1.0, 0.0, -1.0]))[0] > 0.1


def test_masks_label_train_crops_only(tmp_path):
    m = np.zeros((400, 400), np.uint8)
    m[:40, :40] = 255                                             # a lesion in the top-left corner
    for k in ("EX", "HE"):
        (tmp_path / "train" / k).mkdir(parents=True)
    for name in ("a", "b"):
        Image.fromarray(m).save(tmp_path / "train" / "EX" / f"{name}.tif")
        Image.fromarray(np.zeros_like(m)).save(tmp_path / "train" / "HE" / f"{name}.tif")
    frames = pd.DataFrame(dict(path=["x/a.jpg", "x/b.jpg", "x/c.jpg", "x/d.jpg"], split=["train", "test", "train", "train"], y_clip=[2, 2, 0, 3]))
    lab, masked = lesion_labels(frames, tmp_path)
    assert lab[0].tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0]         # only the top-left crop touches the lesion
    assert (lab[1] == -1).all() and (lab[2] == 0).all() and (lab[3] == -1).all()
    assert masked.tolist() == [True, False, False, False]
