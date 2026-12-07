"""Checks of the window geometry used for V* Bench (scripts/vstar.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vstar import halves, holds_target, target_window, window_tokens  # noqa: E402

from eyes.geometry import boxes  # noqa: E402


def test_window_tokens_cover_each_window():
    m = window_tokens(14)                                   # 14 x 14 patch grid of a /16 encoder at 224 px
    assert m.shape == (9, 14, 14)
    assert m[0].sum() == 7 * 7 and m[4].sum() == 8 * 8      # corner window and centre window
    assert m.any(0).all()                                   # every token lies in some window


def test_target_window_holds_the_target():
    rng = np.random.default_rng(0)
    for _ in range(200):
        W, H = rng.integers(800, 4000, size=2)
        w, h = rng.integers(5, 100, size=2)
        x, y = rng.integers(0, W - w), rng.integers(0, H - h)
        q = dict(bbox=[[x, y, w, h]])
        k = target_window(q, (W, H))
        c = ((x + w / 2) / W, (y + h / 2) / H)
        b = boxes()[k]
        assert b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3]
        assert holds_target(q, (W, H))[k - 1]


def test_halves_split_in_two():
    ids = [f"q{i}" for i in range(191)]
    first = halves(ids)
    assert sum(first) == 95 and halves(ids) == first          # fixed by seed 0
