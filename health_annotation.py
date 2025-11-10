#!/usr/bin/env python3
"""
health_annotation.py

1) Detect lettuce plants with Roboflow
2) Track them across frames with Kalman (SORT-style)
3) Crop, pad & resize each ROI → YOLOv8-seg
4) Mask-area filter + per-segment labels
5) Smooth state via majority vote & exponential score
6) Slow down output video
"""

import os
import cv2
import numpy as np
import torch
from collections import deque
from inference_sdk import InferenceHTTPClient
from ultralytics import YOLO

# ───────── USER SETTINGS ─────────────────────────────────
API_KEY      = os.getenv("ROBOFLOW_API_KEY", "your_roboflow_api_key_here")  # Set ROBOFLOW_API_KEY environment variable
API_URL      = "https://serverless.roboflow.com"
MODEL_ID     = "lettuce-plant-counting/1"

INPUT_VIDEO  = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\test_video_r2l_v1.mp4"
YOLO_WEIGHTS = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\health_model_1.pt"
OUTPUT_VIDEO = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\health_outputs\test_video_annotated_r2l_v3.mp4"


CONF_THRES   = 0.30
DEVICE       = "cpu"       # or "cuda:0"
SLOW_FACTOR  = 2.0         # 2.0 = half-speed

# ───────── COLOR & THRESHOLDS ────────────────────────────
STRESS_COLORS = {
    "leaf_necrotic":  (  0,   0,   0),  # black
    "leaf_spot":      (128,   0, 128),  # purple
    "leaf_tipburn":   (255,   0, 255),  # pink
    "leaf_yellowing": (  0, 255, 255),  # yellow
}
BOX_COLOR = {"Stressed": (0,0,255), "Healthy": (0,255,0)}
IOU_THRESHOLD    = 0.3
AREA_THRESH      = 0.01    # ignore stress masks <1% of ROI
VOTE_WINDOW      = 5
VOTE_REQUIRED    = 3
SCORE_ALPHA      = 0.8     # exp smoothing
SCORE_THRESH     = 0.1
MAX_MISSES       = 5       # delete track after 5 missed frames
MODEL_SIZE       = 640     # resize ROI to 640×640

# ───────── SORT-STYLE TRACK CLASS ────────────────────────
class Track:
    _id_counter = 0

    def __init__(self, bbox, init_score, init_flag):
        # unique ID
        Track._id_counter += 1
        self.id = Track._id_counter

        # state history & smoothing
        self.history = deque([init_flag], maxlen=VOTE_WINDOW)
        self.smoothed = init_score

        # lifecycle
        self.misses = 0
        self.matched = True

        # latest bbox (x1,y1,x2,y2)
        self.bbox = bbox

        # Kalman filter: state=[cx,cy,w,h, vx,vy,vw,vh], meas=[cx,cy,w,h]
        self.kf = cv2.KalmanFilter(8,4)
        # transition: x' = x + v
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i+4] = 1.0
        # measure x,y,w,h
        self.kf.measurementMatrix = np.zeros((4,8), dtype=np.float32)
        self.kf.measurementMatrix[:4, :4] = np.eye(4, dtype=np.float32)
        # noise
        self.kf.processNoiseCov     = np.eye(8, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self.kf.errorCovPost        = np.eye(8, dtype=np.float32)

        # init state
        cx = (bbox[0]+bbox[2])/2
        cy = (bbox[1]+bbox[3])/2
        w  = bbox[2]-bbox[0]
        h  = bbox[3]-bbox[1]
        self.kf.statePost = np.array([cx,cy,w,h,0,0,0,0], dtype=np.float32)

    def predict(self):
        pred = self.kf.predict().flatten()
        cx, cy, w, h = pred[:4]
        x1 = cx - w/2
        y1 = cy - h/2
        x2 = cx + w/2
        y2 = cy + h/2
        self.bbox = [x1,y1,x2,y2]
        return self.bbox

    def update(self, bbox, score, flag):
        # correct KF
        cx = (bbox[0]+bbox[2])/2
        cy = (bbox[1]+bbox[3])/2
        w  = bbox[2]-bbox[0]
        h  = bbox[3]-bbox[1]
        meas = np.array([cx,cy,w,h], dtype=np.float32)
        self.kf.correct(meas)

        # smoothing & vote
        self.smoothed = SCORE_ALPHA*self.smoothed + (1-SCORE_ALPHA)*score
        self.history.append(flag)

        # reset misses & mark matched
        self.misses = 0
        self.matched = True
        self.bbox = bbox

    def mark_missed(self):
        self.misses += 1
        self.matched = False

    @property
    def state(self):
        # majority vote OR smoothed threshold
        stressed_votes = sum(self.history)
        if stressed_votes >= VOTE_REQUIRED or self.smoothed > SCORE_THRESH:
            return "Stressed"
        return "Healthy"


# ───────── IOU UTILITY ──────────────────────────────────
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    denom = areaA + areaB - inter
    return inter/denom if denom>0 else 0


def main():
    # 1) Roboflow client
    rf = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

    # 2) YOLOv8-seg model
    seg_model = YOLO(YOLO_WEIGHTS)
    seg_model.model.to(torch.device(DEVICE))

    # 3) Video setup
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise FileNotFoundError(INPUT_VIDEO)
    w, h   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps/SLOW_FACTOR, (w,h))

    tracks = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # 1) Detect plants
        preds = rf.infer(frame, model_id=MODEL_ID).get("predictions", [])
        detections = []
        for p in preds:
            if p["confidence"] < CONF_THRES:
                continue
            cx, cy, bw, bh = p["x"], p["y"], p["width"], p["height"]
            x1 = int(cx - bw/2); y1 = int(cy - bh/2)
            x2 = int(cx + bw/2); y2 = int(cy + bh/2)
            # pad 10%
            pad_w = int(0.1 * bw); pad_h = int(0.1 * bh)
            x1 = max(0, x1-pad_w); y1 = max(0, y1-pad_h)
            x2 = min(w, x2+pad_w); y2 = min(h, y2+pad_h)
            detections.append([x1,y1,x2,y2])

        # 2) Predict track positions
        for tr in tracks:
            tr.predict()
            tr.matched = False

        # 3) Build IoU matrix
        M = len(tracks); N = len(detections)
        iou_mat = np.zeros((M,N))
        for i,tr in enumerate(tracks):
            for j,det in enumerate(detections):
                iou_mat[i,j] = iou(tr.bbox, det)

        # 4) Greedy match by highest IoU
        matched_tr, matched_det = set(), set()
        for (i,j) in sorted(((i,j) for i in range(M) for j in range(N)),
                            key=lambda x: iou_mat[x[0],x[1]], reverse=True):
            if iou_mat[i,j] < IOU_THRESHOLD: 
                break
            if i in matched_tr or j in matched_det: 
                continue
            matched_tr.add(i); matched_det.add(j)
            # run segmentation on that detection crop
            x1,y1,x2,y2 = detections[j]
            roi = frame[y1:y2, x1:x2]
            # resize to MODEL_SIZE
            roi_resized = cv2.resize(roi, (MODEL_SIZE, MODEL_SIZE))
            seg = seg_model.predict(roi_resized, verbose=False, device=DEVICE)[0]

            # compute stress fraction & overlay
            stressed = False
            mask_area = 0
            total_area = roi_resized.shape[0]*roi_resized.shape[1]
            overlay = roi_resized.copy()

            if seg.masks is not None and len(seg.boxes):
                for m_raw,ci in zip(seg.masks.data, seg.boxes.cls.cpu().numpy()):
                    cname = seg.names[int(ci)]
                    if cname=="leaf_healthy":
                        continue
                    colour = STRESS_COLORS.get(cname,(0,0,255))
                    mask_raw = m_raw.cpu().numpy().astype(np.uint8)
                    mask_rsz = cv2.resize(mask_raw, (roi_resized.shape[1], roi_resized.shape[0]),
                                          interpolation=cv2.INTER_NEAREST).astype(bool)
                    area = mask_rsz.sum()
                    if area/total_area < AREA_THRESH:
                        continue
                    stressed = True
                    mask_area += area
                    # overlay
                    col_arr = np.array(colour, np.uint8).reshape(1,1,3)
                    overlay[mask_rsz] = (0.5*overlay[mask_rsz] + 0.5*col_arr).astype(np.uint8)
                    # label
                    ys,xs = np.where(mask_rsz)
                    if len(xs):
                        cxm, cym = int(xs.mean()), int(ys.mean())
                        cv2.putText(overlay, cname.split("_")[1],
                                    (cxm,cym), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)

            # backproject overlay
            overlay_back = cv2.resize(overlay, (x2-x1, y2-y1))
            frame[y1:y2, x1:x2] = overlay_back

            # compute fraction & flag
            frac = mask_area/total_area
            flag = stressed

            # update track
            tracks[i].update(detections[j], frac, flag)

        # 5) unmatched tracks = missed
        for idx,tr in enumerate(tracks):
            if not tr.matched:
                tr.mark_missed()
        # 6) unmatched detections = new tracks
        for j,det in enumerate(detections):
            if j not in matched_det:
                # run same segmentation for init
                x1,y1,x2,y2 = det
                roi = frame[y1:y2, x1:x2]
                roi_r = cv2.resize(roi,(MODEL_SIZE,MODEL_SIZE))
                seg = seg_model.predict(roi_r, verbose=False, device=DEVICE)[0]
                stressed=False; mask_area=0; total_area=MODEL_SIZE*MODEL_SIZE
                if seg.masks is not None and len(seg.boxes):
                    for m_raw,ci in zip(seg.masks.data, seg.boxes.cls.cpu().numpy()):
                        cname=seg.names[int(ci)]
                        if cname=="leaf_healthy": continue
                        mask_rsz = cv2.resize(m_raw.cpu().numpy().astype(np.uint8),
                                               (MODEL_SIZE,MODEL_SIZE),
                                               interpolation=cv2.INTER_NEAREST).astype(bool)
                        if mask_rsz.sum()/total_area < AREA_THRESH:
                            continue
                        stressed=True
                        mask_area += mask_rsz.sum()
                frac = mask_area/total_area
                flag = stressed
                tracks.append(Track(det, frac, flag))

        # 7) remove dead tracks
        tracks = [tr for tr in tracks if tr.misses <= MAX_MISSES]

        # 8) draw all matched tracks
        for tr in tracks:
            if not tr.matched:
                continue
            x1,y1,x2,y2 = map(int, tr.bbox)
            state = tr.state
            col   = BOX_COLOR[state]
            cv2.rectangle(frame, (x1,y1),(x2,y2), col, 2)
            cv2.putText(frame, f"{tr.id}:{state}",
                        (x1, max(0,y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

        out.write(frame)
        if frame_idx % 50 == 0:
            print(f"Processed frame {frame_idx}")

    cap.release()
    out.release()
    print("✅ Finished — saved to:", OUTPUT_VIDEO)


if __name__ == "__main__":
    main()
