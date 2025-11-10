#!/usr/bin/env python3
"""
detect_full_tray.py

Detect exactly 9 plants in a 3×3 tray image.

Usage:
    python detect_full_tray.py tray.jpg best.pt

Output:
    tray_full_pred.jpg  ← annotated with 9 boxes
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
        cv2.rectangle(out,(int(x1),int(y1)),(int(x2),int(y2)),color,thickness)
    return out

def yolo_boxes(model, img, imgsz=640, conf=0.05):
    """Run YOLOv8 (TTA) → return (N×4) boxes + (N,) scores."""
    r = model.predict(img, imgsz=imgsz, conf=conf,
                      iou=0.7, augment=True, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

def cell_nms(boxes, scores, iou_thr=0.3, minr=0.25, maxr=2.0):
    """TorchVision NMS + area filter inside one cell."""
    if len(boxes)==0:
        return np.zeros((0,4)), np.zeros((0,))
    b = torch.tensor(boxes, dtype=torch.float32)
    s = torch.tensor(scores, dtype=torch.float32)
    keep = nms(b, s, iou_thr)
    b = b[keep].numpy(); s = s[keep].numpy()
    # area filter
    areas = (b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    med   = np.median(areas) if len(areas)>0 else 0
    ok    = (areas>med*minr)&(areas<med*maxr)
    return b[ok], s[ok]

def blob_box(crop):
    """Largest green blob in crop."""
    hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (25,40,40), (90,255,255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                             np.ones((5,5),np.uint8), 2)
    cnts,_ = cv2.findContours(mask,
                              cv2.RETR_EXTERNAL,
                              cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    x,y,w,h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    return np.array([x,y,x+w,y+h])

def main():
    if len(sys.argv)!=3:
        print("Usage: python detect_full_tray.py <tray.jpg> <model.pt>")
        sys.exit(1)

    img = cv2.imread(sys.argv[1])
    if img is None:
        print("❌ Bad tray image"); sys.exit(1)
    model = YOLO(sys.argv[2])

    H,W = img.shape[:2]
    rows,cols = 3,3
    cell_h, cell_w = H//rows, W//cols

    out_boxes = []
    # iterate 3×3 grid
    for r in range(rows):
        for c in range(cols):
            x0,y0 = c*cell_w, r*cell_h
            x1,y1 = x0+cell_w, y0+cell_h
            crop = img[y0:y1, x0:x1]

            # 1) YOLO on cell
            b,s = yolo_boxes(model, cv2.resize(crop,(640,640)), imgsz=640)
            # rescale to full image coords
            b[:,[0,2]] = x0 + b[:,[0,2]]*(cell_w/640)
            b[:,[1,3]] = y0 + b[:,[1,3]]*(cell_h/640)

            # 2) NMS + area filter inside cell
            b,s = cell_nms(b,s)

            # 3) pick best or fallback
            if len(b)>=1:
                idx = np.argmax(s)
                out_boxes.append(b[idx])
            else:
                blob = blob_box(crop)
                if blob is not None:
                    blob[[0,2]] += x0
                    blob[[1,3]] += y0
                    out_boxes.append(blob)

    # draw & save
    out = draw(img, np.array(out_boxes))
    cv2.imwrite("tray_full_pred.jpg", out)
    print(f"✅ Detected {len(out_boxes)} boxes → tray_full_pred.jpg")

if __name__=="__main__":
    main()
