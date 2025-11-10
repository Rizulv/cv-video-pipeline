#!/usr/bin/env python3
"""
detect_two_plants_vert_tv.py

Detect exactly TWO vertically stacked plants in a tray crop,
using TorchVision NMS to avoid the amax() error.

Usage:
    python detect_two_plants_vert_tv.py tray.jpg best.pt

Output:
    tray_pred.jpg   ← annotated with 2 boxes
"""

import sys
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from torchvision.ops import nms

def draw(img, boxes, color=(0,255,0), thickness=2):
    out = img.copy()
    for x1,y1,x2,y2 in boxes:
        cv2.rectangle(out, (int(x1),int(y1)), (int(x2),int(y2)), color, thickness)
    return out

def yolo_boxes(model, img, imgsz=960, conf=0.05):
    r = model.predict(img,
                      imgsz=imgsz,
                      conf=conf,
                      iou=0.7,
                      augment=True,
                      verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

def nms_area(boxes, scores, iou_thr=0.3, area_min=0.25, area_max=2.0):
    # 1) Early out
    if len(boxes) == 0:
        return boxes, scores

    # 2) TorchVision NMS
    bt = torch.tensor(boxes, dtype=torch.float32)
    st = torch.tensor(scores, dtype=torch.float32)
    keep = nms(bt, st, iou_thr)
    bt = bt[keep].numpy()
    st = st[keep].numpy()

    # 3) Filter by area ratio
    areas = (bt[:,2]-bt[:,0]) * (bt[:,3]-bt[:,1])
    med   = np.median(areas) if len(areas)>0 else 0
    ok    = (areas > med*area_min) & (areas < med*area_max)
    return bt[ok], st[ok]

def blob_box(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (25,40,40), (90,255,255))
    mask = cv2.morphologyEx(mask,
                            cv2.MORPH_CLOSE,
                            np.ones((5,5),np.uint8), 2)
    cnts,_ = cv2.findContours(mask,
                              cv2.RETR_EXTERNAL,
                              cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    x,y,w,h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    return np.array([x, y, x+w, y+h])

def main():
    if len(sys.argv) != 3:
        print("Usage: python detect_two_plants_vert_tv.py <image.jpg> <model.pt>")
        sys.exit(1)

    img = cv2.imread(sys.argv[1])
    if img is None:
        print("❌ Could not read image"); sys.exit(1)
    model = YOLO(sys.argv[2])

    H, W = img.shape[:2]
    half = H // 2

    # ─ STEP 1: whole‐image hi‐res
    b, s = yolo_boxes(model, cv2.resize(img, (960,960)))
    b[:,[0,2]] *= W/960
    b[:,[1,3]] *= H/960
    b, s      = nms_area(b, s)
    if len(b) == 2:
        final, method = b, "whole-image hi-res"
    else:
        # ─ STEP 2: top/bottom halves
        all_b, all_s = [], []
        for y0,y1 in [(0,half),(half,H)]:
            crop = img[y0:y1]
            bb, ss = yolo_boxes(model,
                                cv2.resize(crop, (640,640)),
                                imgsz=640)
            # rescale to full‐image coords
            bb[:,[0,2]] *= W/640
            bb[:,[1,3]]  = y0 + bb[:,[1,3]] * ((y1-y0)/640)
            all_b.extend(bb); all_s.extend(ss)
        fb, fs = nms_area(np.array(all_b), np.array(all_s))
        if len(fb) == 2:
            final, method = fb, "half-split YOLO"
        else:
            # ─ STEP 3: blob fallback
            new = []
            for y0,y1 in [(0,half),(half,H)]:
                # find any hit in this half
                hits = [bb for bb in fb
                        if y0 <= (bb[1]+bb[3])/2 < y1]
                if hits:
                    new.append(hits[np.argmax(fs)])
                else:
                    bb = blob_box(img[y0:y1])
                    if bb is not None:
                        bb[[1,3]] += y0
                        new.append(bb)
            final, method = np.array(new), "half-split + blob fallback"

    # Draw & save
    out = draw(img, final)
    cv2.imwrite("tray_pred.jpg", out)
    print(f"✅ {method}: {len(final)} boxes → tray_pred.jpg")

if __name__ == "__main__":
    main()
