"""Native full-frame and overlapping tile ball redetection, diagnostic only."""
from __future__ import annotations

import math
from typing import Any

import cv2

from .qwen_ball_evidence import BallObservation, people_at, valid_box


def tile_bounds(width: int, height: int, size: int = 768) -> list[tuple[int,int,int,int]]:
    def starts(length):
        return sorted(set([*range(0, max(1, length-size+1), size*3//4), max(0,length-size)]))
    return [(x,y,min(width,x+size),min(height,y+size)) for y in starts(height) for x in starts(width)]


def iou(a, b) -> float:
    area=lambda c: (c[2]-c[0])*(c[3]-c[1])
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/max(1e-9,area(a)+area(b)-overlap)


def deduplicate(detections):
    kept=[]
    for box,confidence in sorted(detections,key=lambda x:-x[1]):
        if not any(iou(box,other)>=.5 for other,_ in kept):
            kept.append((box,confidence))
    return kept


class TiledBallDetector:
    def __init__(self, checkpoint: str):
        self.checkpoint=checkpoint
        self.model=None
        self.class_ids=None

    def __call__(self, frame):
        if self.model is None:
            import torch
            from ultralytics import YOLO
            from .detection import _precision_kwargs
            self.precision_kwargs=_precision_kwargs(False,explicit_fp32=True)
            self.model=YOLO(self.checkpoint)
            self.device=0 if torch.cuda.is_available() else "cpu"
            self.class_ids=[int(k) for k,v in self.model.names.items() if str(v).lower().replace("_"," ") in ("ball","sports ball","football","soccer ball")]
            if not self.class_ids:
                raise ValueError("Ball model has no ball/sports ball/football/soccer ball class")
        h,w=frame.shape[:2]
        bounds=list(dict.fromkeys([(0,0,w,h),*tile_bounds(w,h)]))
        detections=[]
        for x,y,x2,y2 in bounds:
            result=self.model.predict(frame[y:y2,x:x2],classes=self.class_ids,conf=.06,
                imgsz=1920 if max(x2-x,y2-y)>=1200 else 1280,device=self.device,verbose=False,**self.precision_kwargs)[0]
            for box,confidence in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist()):
                a,b,c,d=box
                if valid_box(box) and math.isfinite(confidence) and confidence>=.06 and 0<=a<c<=x2-x and 0<=b<d<=y2-y:
                    detections.append(((a+x,b+y,c+x,d+y),float(confidence)))
        return deduplicate(detections)

    def close(self):
        self.model=None


def native_search(manifest, candidate, store, detector, stamps, seen: set[int], *, progress=None, on_frame=None):
    """Use actual decoded frame coordinates; never inject predicted/occluded positions."""
    source,_=manifest.locate(candidate.trigger_time)
    observations=[]
    diagnostics={"requested":len(stamps),"decoded":0,"frames_with_ball":0,"observations":0,"read_errors":0}
    cap=cv2.VideoCapture(str(source.path))
    try:
        ordered = sorted(set(stamps))
        for n,stamp in enumerate(ordered,1):
            if progress and (n == 1 or n % 10 == 0 or n == len(ordered)):
                progress(n,len(ordered))
            if not source.global_start_seconds<=stamp<source.global_end_seconds:
                continue
            local=stamp-source.global_start_seconds
            cap.set(cv2.CAP_PROP_POS_MSEC,local*1000)
            ok,frame=cap.read()
            actual=float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000+source.global_start_seconds
            index=int(cap.get(cv2.CAP_PROP_POS_FRAMES))-1
            if not ok or not math.isfinite(actual) or abs(actual-stamp)>.025 or index<0 or not source.global_start_seconds<=actual<source.global_end_seconds:
                diagnostics["read_errors"]+=1
                continue
            if index in seen:
                continue
            seen.add(index)
            if on_frame is not None:
                on_frame(stamp,actual,frame)
            diagnostics["decoded"]+=1
            keeper,others=people_at(store,actual)
            boxes=detector(frame)
            diagnostics["frames_with_ball"]+=bool(boxes)
            for box,confidence in boxes:
                observations.append(BallObservation(actual,box,confidence,keeper,other_people=others))
    finally:
        cap.release()
    diagnostics["observations"]=len(observations)
    return observations,diagnostics


def merge_observations(values, source_start: float, fps: float):
    """Deduplicate overlapping detections at exact source frame indices."""
    from dataclasses import replace
    groups={}
    for item in values:
        index=round((item.timestamp-source_start)*fps)
        groups.setdefault(index,[]).append(item)
    result=[]
    for index,group in sorted(groups.items()):
        selected=[]
        for item in sorted(group,key=lambda x:-x.confidence):
            if any(iou(item.box,x.box)>=.5 for x in selected):
                continue
            selected.append(item)
        result.extend(replace(item,timestamp=source_start+index/fps,flags=[]) for item in selected)
    return result
