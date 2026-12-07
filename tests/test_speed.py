"""The Swedish Traffic Signs annotation reader used to build the speed-limit photos (eyes/data.py)."""
import numpy as np
import pandas as pd

from eyes.boxes import crop_labels
from eyes.data import read_sts


def test_read_sts_boxes_and_skips(tmp_path):
    f = tmp_path / "annotations.txt"
    f.write_text("1Image000001.jpg:\n"
                 "1Image000006.jpg:VISIBLE, 700.5, 300.0, 660.0, 260.0, PROHIBITORY, 70_SIGN;MISC_SIGNS;\n"
                 "2Image000011.jpg:BLURRED, 100.0, 90.0x, 80.0, 70.0, OTHER, PEDESTRIAN_CROSSING;\n")
    rows = read_sts(f)
    assert [r[0] for r in rows] == ["1Image000001.jpg", "1Image000006.jpg", "2Image000011.jpg"]
    assert rows[0][1] == []                                       # no sign at all
    assert rows[1][1] == [("VISIBLE", [660.0, 260.0, 700.5, 300.0], "70_SIGN")]   # upper left first, MISC_SIGNS skipped
    assert rows[2][1][0][1] == [80.0, 70.0, 100.0, 90.0]          # a stray character after a number is dropped


def test_sign_crops_from_boxes():
    # a sign near the top left corner is held by crop 1 only, the photo without a sign has every crop empty
    frames = pd.DataFrame(dict(path=["Set1/a.jpg", "Set1/b.jpg"], y_frame=[1, 0]))
    det = {"a.jpg": [(1.0, 0.05, 0.05, 0.03, 0.04)]}
    out = crop_labels(frames, det)
    assert out[0, 0] == 1 and (out[0, 1:] == 0).all()
    assert (out[1] == 0).all()
    assert np.issubdtype(out.dtype, np.integer)
