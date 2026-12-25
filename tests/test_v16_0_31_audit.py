import json
from types import SimpleNamespace
import numpy as np
from PIL import Image
from goalkeeper_highlights import classification
from goalkeeper_highlights.models import Candidate


def test_lossless_input_audit(tmp_path, monkeypatch):
    class Capture:
        def set(self, *args): pass
        def get(self, *args): return 1000.
        def read(self): return True, np.zeros((100, 160, 3), dtype=np.uint8)
        def release(self): pass
    monkeypatch.setattr(classification.cv2, "VideoCapture", lambda path: Capture())
    candidate = Candidate(0., 2., 1., 0., None, action_start=.5, action_end=1.5)
    images = classification.extract_frames("video.mp4", candidate, 5,
        lambda t: (20, 20, 40, 60), lambda t: (30, 30, 35, 35), tmp_path)
    audit = json.loads((tmp_path / "frames.json").read_text())
    assert len(audit["frames"]) == len(images)
    for row, image in zip(audit["frames"], images):
        with Image.open(tmp_path / row["input"]) as saved:
            assert saved.tobytes() == image.tobytes()
        assert row["crop_bounds"] is not None
        assert (tmp_path / row["original"]).is_file()
