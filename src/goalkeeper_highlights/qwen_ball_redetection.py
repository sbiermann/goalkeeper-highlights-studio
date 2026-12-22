"""Bounded native ROI ball-only retry for the isolated evidence audit."""
from __future__ import annotations

import math
from typing import Any, Callable

import cv2

from .qwen_ball_evidence import BallObservation, valid_box, people_at, OBSERVATION_TOLERANCE

MAX_RETRY_FRAMES = 25
RETRY_CONFIDENCE = .06


def retry_ball_observations(manifest: Any, store: Any, candidate: Any, center: float,
                            predict: Callable[[Any], Any], *, radius: float=1.2, padding: float=1.5) -> tuple[list[BallObservation], dict[str, Any]]:
    """Redetect from decoded native pixels, never from Qwen-resized images.

    Keep local detections ephemeral and use the same trajectory validation as
    cached detections. No detector/keeper state or analysis database writes.
    """
    source, _ = manifest.locate(center)
    start = max(float(candidate.review_start), center-radius, source.global_start_seconds)
    end = min(float(candidate.review_end), center+radius, math.nextafter(source.global_end_seconds,-math.inf))
    times = sorted({min(end,max(start,center+i*radius/12)) for i in range(-12,13)}) if end>=start else []
    report: dict[str,Any] = {"status":"completed","requested_frames":len(times),"decoded_frames":0,
                            "attempted_frames":0,"observations":0,"frames":[],"center":center,"radius":radius,"padding":padding}
    observations = []
    seen = set()
    cap = cv2.VideoCapture(str(source.path))
    try:
        for timestamp in times[:MAX_RETRY_FRAMES]:
            local = timestamp-source.global_start_seconds
            cap.set(cv2.CAP_PROP_POS_MSEC,local*1000)
            ok,frame = cap.read()
            if not ok:
                report["frames"].append({"timestamp":timestamp,"status":"read_failed"})
                continue
            position = float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000
            index = float(cap.get(cv2.CAP_PROP_POS_FRAMES))-1
            actual = source.global_start_seconds+position
            if (not math.isfinite(position) or abs(position-local)>.025
                    or not source.global_start_seconds<=actual<source.global_end_seconds
                    or index<0 or index in seen):
                continue
            seen.add(index)
            report["decoded_frames"] += 1
            keeper,others=people_at(store,actual) if hasattr(store,"connection") else (store.keeper_box_at(actual),())
            if not keeper or not valid_box(keeper):
                continue
            # At most a modest portion of the native picture around the
            # confirmed keeper. Include the surrounding incoming/outgoing path.
            h,w = frame.shape[:2]
            pad = max(32.,padding*(keeper[3]-keeper[1]))
            x1,y1=max(0,math.floor(keeper[0]-pad)),max(0,math.floor(keeper[1]-pad))
            x2,y2=min(w,math.ceil(keeper[2]+pad)),min(h,math.ceil(keeper[3]+pad))
            if padding>=3.:
                x1,y1,x2,y2=0,0,w,h
            if x2<=x1 or y2<=y1:
                continue
            results = predict(frame[y1:y2,x1:x2])
            report["attempted_frames"] += 1
            added=0
            for box,confidence in results:
                if not valid_box(box) or not math.isfinite(confidence) or confidence<RETRY_CONFIDENCE:
                    continue
                a,b,c,d=box
                if not 0<=a<c<=x2-x1 or not 0<=b<d<=y2-y1:
                    continue
                observations.append(BallObservation(actual,(a+x1,b+y1,c+x1,d+y1),confidence,keeper,other_people=others))
                added+=1
            report["frames"].append({"timestamp":actual,"decoder_frame_index":index,
                                     "crop_bounds":[x1,y1,x2,y2],"detections":added})
    finally:
        cap.release()
    report["observations"]=len(observations)
    return observations,report


class NativeBallDetector:
    """Lazy CPU predictor; does not displace resident Qwen weights on CUDA."""
    def __init__(self, config: dict[str,Any]) -> None:
        self.config=config
        self.model=None

    def __call__(self, crop: Any) -> list[tuple[tuple[float,float,float,float],float]]:
        if self.model is None:
            from ultralytics import YOLO
            self.model=YOLO(self.config["yolo"]["model"])
        result=self.model.predict(crop,classes=[32],conf=RETRY_CONFIDENCE,imgsz=1920 if max(crop.shape[:2])>=1200 else 1280,
                                  device="cpu",verbose=False)[0]
        return [(tuple(map(float,b)),float(c)) for b,c in
                zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist())]
