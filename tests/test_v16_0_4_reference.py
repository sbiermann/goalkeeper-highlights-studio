import numpy as np
from goalkeeper_highlights.detection import Box, KeeperIdentity, PERSON_CLASS


def test_reference_updates_only_after_confirmed_handover(monkeypatch):
    frame = np.zeros((80, 160, 3), dtype=np.uint8)
    old = Box(10., 10., 22., 45., .9, PERSON_CLASS, 1)
    new = Box(40., 10., 52., 45., .9, PERSON_CLASS, 2)
    identity = KeeperIdentity(frame, old, {"reid_confirmation_frames": 2, "reid_new_track_min_margin": 0.0}, 160, 80)
    initial = np.zeros((8, 8), dtype=np.float32)
    current = np.ones((8, 8), dtype=np.float32)
    identity.reference_hist = initial.copy()
    monkeypatch.setattr(identity, "_score_all", lambda *_: [(0.9, new, {"reference_colour": .9, "continuity": .9})])
    monkeypatch.setattr("goalkeeper_highlights.keeper_identity._appearance_histogram", lambda *_: current.copy())
    assert identity.match(frame, [new], 1.0) is None
    assert np.array_equal(identity.reference_hist, initial)
    result = identity.match(frame, [new], 2.0)
    assert result is not None and result.reidentified
    assert np.allclose(identity.reference_hist, .1)


def test_spdx_license_metadata():
    from pathlib import Path
    import tomllib
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    assert project["license"] == "Apache-2.0"
    assert tuple(map(int, project["version"].split("."))) >= (0, 16, 4)
