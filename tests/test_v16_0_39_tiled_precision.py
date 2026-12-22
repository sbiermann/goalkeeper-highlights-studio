"""Regression: current Ultralytics must not get legacy half on every tile."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from goalkeeper_highlights.vlm_ball_search import TiledBallDetector, tile_bounds


@pytest.mark.parametrize("cfg,expected",[
    ({"quantize":None},{"quantize":32}),
    ({"half":False},{"half":False}),
])
def test_tiled_ball_search_uses_installed_fp32_api(monkeypatch,cfg,expected):
    import ultralytics
    import ultralytics.cfg
    calls=[]
    class Model:
        names={32:"sports ball"}
        def predict(self,frame,**kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.empty((0,4)),conf=torch.empty(0)))]
    monkeypatch.setattr(ultralytics.cfg,"DEFAULT_CFG_DICT",cfg)
    monkeypatch.setattr(ultralytics,"YOLO",lambda *a:Model())
    detector=TiledBallDetector("test.pt")
    frame=np.zeros((1080,1920,3),dtype=np.uint8)
    assert detector(frame)==[]
    assert len(calls)==1+len(tile_bounds(1920,1080))
    for kwargs in calls:
        assert {k:v for k,v in kwargs.items() if k in ("half","quantize")}==expected
        assert kwargs["conf"]==.06 and kwargs["classes"]==[32]
        assert kwargs["imgsz"] in (1280,1920)
