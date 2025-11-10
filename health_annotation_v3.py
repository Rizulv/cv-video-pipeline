#!/usr/bin/env python3
"""
health_annotation_presentable.py

- Zoom frame by ZOOM_FACTOR
- Draw legend at top with colour guide
- Remove gray severity bar background
- Increase font sizes for clarity
- Rest of pipeline as before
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
OUTPUT_VIDEO = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\health_outputs\test_video_annotated_r2l_v5.mp4"

CONF_THRES    = 0.30
DEVICE        = "cpu"       # or "cuda:0"
SLOW_FACTOR   = 2.0         # 2.0 = half speed
ZOOM_FACTOR   = 1.1         # >1.0 zoom in slightly
LEGEND_HEIGHT = 60          # px

# ───────── COLOURS & THRESHOLDS ──────────────────────────
STRESS_COLORS = {
    "leaf_necrotic":  (  0,   0,   0),  # black
    "leaf_spot":      (128,   0, 128),  # purple
    "leaf_tipburn":   (255,   0, 255),  # pink
    "leaf_yellowing": (  0, 255, 255),  # yellow
}
BOX_COLOR      = {"Stressed": (0, 0, 255), "Healthy": (0, 255, 0)}
IOU_THRESHOLD  = 0.3
AREA_THRESH    = 0.01
VOTE_WINDOW    = 5
VOTE_REQUIRED  = 3
SCORE_ALPHA    = 0.8
SCORE_THRESH   = 0.1
MAX_MISSES     = 5
MODEL_SIZE     = 640

FONT_LG = cv2.FONT_HERSHEY_SIMPLEX  # large font
FONT_SM = cv2.FONT_HERSHEY_SIMPLEX  # small font

# ───────── SORT-STYLE TRACK CLASS ────────────────────────
class Track:
    _id_counter = 0

    def __init__(self, bbox, init_score, init_flag):
        Track._id_counter += 1
        self.id        = Track._id_counter
        self.history   = deque([init_flag], maxlen=VOTE_WINDOW)
        self.smoothed  = init_score
        self.misses    = 0
        self.matched   = True
        self.bbox      = bbox

        # Kalman filter: 8 state dims, 4 measurement dims
        self.kf = cv2.KalmanFilter(8, 4)
        # Transition: x' = x + v
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i+4] = 1.0

        # Measurement matrix
        self.kf.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        self.kf.measurementMatrix[:4, :4] = np.eye(4, dtype=np.float32)

        # Noise covariances
        self.kf.processNoiseCov     = np.eye(8, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self.kf.errorCovPost        = np.eye(8, dtype=np.float32)

        # Initialize state [cx, cy, w, h, vx.., vy.., vw.., vh..]
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w  = x2 - x1
        h  = y2 - y1
        self.kf.statePost = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float32)

    def predict(self):
        pred = self.kf.predict().flatten()
        cx, cy, w, h = pred[:4]
        self.bbox = [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
        return self.bbox

    def update(self, bbox, score, flag):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w  = x2 - x1
        h  = y2 - y1
        meas = np.array([cx, cy, w, h], dtype=np.float32)
        self.kf.correct(meas)

        # Exponential smoothing + vote history
        self.smoothed = SCORE_ALPHA*self.smoothed + (1-SCORE_ALPHA)*score
        self.history.append(flag)

        # Reset misses, mark matched
        self.misses  = 0
        self.matched = True
        self.bbox    = bbox

    def mark_missed(self):
        self.misses += 1
        self.matched = False

    @property
    def state(self):
        votes = sum(self.history)
        if votes >= VOTE_REQUIRED or self.smoothed > SCORE_THRESH:
            return "Stressed"
        return "Healthy"

# ───────── IOU FUNCTION ──────────────────────────────────
def iou(a, b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = (a[2]-a[0])*(a[3]-a[1])
    areaB = (b[2]-b[0])*(b[3]-b[1])
    denom = areaA + areaB - inter
    return inter/denom if denom>0 else 0

# ───────── MAIN PIPELINE ─────────────────────────────────
def main():
    rf        = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)
    seg_model = YOLO(YOLO_WEIGHTS)
    seg_model.model.to(torch.device(DEVICE))

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise FileNotFoundError(INPUT_VIDEO)
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0

    os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps/SLOW_FACTOR,
        (fw, fh)
    )

    tracks    = []
    frame_idx = 0

    # Precompute legend items
    legend = [
        ("Healthy", BOX_COLOR["Healthy"]),
        ("Stressed", BOX_COLOR["Stressed"]),
        ("Tipburn", STRESS_COLORS["leaf_tipburn"]),
        ("Spot", STRESS_COLORS["leaf_spot"]),
        ("Yellowing", STRESS_COLORS["leaf_yellowing"]),
        ("Necrosis", STRESS_COLORS["leaf_necrotic"]),
    ]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # --- 0) Zoom
        if ZOOM_FACTOR != 1.0:
            cw = int(fw/ZOOM_FACTOR); ch = int(fh/ZOOM_FACTOR)
            x0 = (fw-cw)//2; y0 = (fh-ch)//2
            frame = frame[y0:y0+ch, x0:x0+cw]
            frame = cv2.resize(frame, (fw, fh))

        # --- 1) Draw legend bar
        cv2.rectangle(frame, (0,0), (fw, LEGEND_HEIGHT), (255,255,255), -1)
        x = 10
        for name, col in legend:
            cv2.rectangle(frame, (x,15), (x+20,35), col, -1)
            cv2.putText(frame, name, (x+25, 32),
                        FONT_SM, 0.6, (0,0,0), 2, cv2.LINE_AA)
            x += 120

        # --- 2) Detect plants
        preds = rf.infer(frame, model_id=MODEL_ID).get("predictions", [])
        dets  = []
        for p in preds:
            if p["confidence"] < CONF_THRES:
                continue
            cx, cy, bw, bh = p["x"], p["y"], p["width"], p["height"]
            x1 = int(cx - bw/2); y1 = int(cy - bh/2)
            x2 = int(cx + bw/2); y2 = int(cy + bh/2)
            # pad 10%
            pad_w = int(bw*0.1); pad_h = int(bh*0.1)
            x1 = max(0, x1-pad_w); y1 = max(0, y1-pad_h)
            x2 = min(fw, x2+pad_w); y2 = min(fh, y2+pad_h)
            dets.append([x1, y1, x2, y2])

        # --- 3) Predict & mark unmatched
        for tr in tracks:
            tr.predict()
            tr.matched = False

        # --- 4) IoU match & update
        M, N = len(tracks), len(dets)
        iou_mat = np.zeros((M, N))
        for i, tr in enumerate(tracks):
            for j, det in enumerate(dets):
                iou_mat[i, j] = iou(tr.bbox, det)

        matched_tr, matched_dt = set(), set()
        for i, j in sorted(
            [(i, j) for i in range(M) for j in range(N)],
            key=lambda x: iou_mat[x], reverse=True
        ):
            if iou_mat[i, j] < IOU_THRESHOLD:
                break
            if i in matched_tr or j in matched_dt:
                continue
            matched_tr.add(i); matched_dt.add(j)

            x1, y1, x2, y2 = dets[j]
            roi = frame[y1:y2, x1:x2]
            roi_r = cv2.resize(roi, (MODEL_SIZE, MODEL_SIZE))

            seg = seg_model.predict(roi_r, verbose=False, device=DEVICE)[0]
            overlay = roi_r.copy()
            stressed = False
            mask_area = 0
            total = MODEL_SIZE*MODEL_SIZE

            if seg.masks is not None and len(seg.boxes):
                for m_raw, ci in zip(seg.masks.data, seg.boxes.cls.cpu().numpy()):
                    cname = seg.names[int(ci)]
                    if cname == "leaf_healthy":
                        continue
                    colour = STRESS_COLORS.get(cname, (0,0,255))
                    m_bin = cv2.resize(
                        m_raw.cpu().numpy().astype(np.uint8),
                        (MODEL_SIZE, MODEL_SIZE),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                    area = m_bin.sum()
                    if area/total < AREA_THRESH:
                        continue
                    stressed = True
                    mask_area += area
                    col_arr = np.array(colour, np.uint8).reshape(1,1,3)
                    overlay[m_bin] = (0.5*overlay[m_bin] + 0.5*col_arr).astype(np.uint8)
                    ys, xs = np.where(m_bin)
                    if len(xs):
                        cxm, cym = int(xs.mean()), int(ys.mean())
                        cv2.putText(overlay, cname.split("_")[1],
                                    (cxm, cym),
                                    FONT_SM, 0.5, colour, 1, cv2.LINE_AA)

            # back to frame
            back = cv2.resize(overlay, (x2-x1, y2-y1))
            frame[y1:y2, x1:x2] = back

            frac = mask_area/total
            tracks[i].update(dets[j], frac, stressed)

        # --- 5) Mark missed
        for tr in tracks:
            if not tr.matched:
                tr.mark_missed()

        # --- 6) Spawn new tracks
        for j, det in enumerate(dets):
            if j in matched_dt:
                continue
            x1, y1, x2, y2 = det
            roi = frame[y1:y2, x1:x2]
            roi_r = cv2.resize(roi, (MODEL_SIZE, MODEL_SIZE))
            seg = seg_model.predict(roi_r, verbose=False, device=DEVICE)[0]

            stressed = False
            mask_area = 0
            total = MODEL_SIZE*MODEL_SIZE
            if seg.masks is not None and len(seg.boxes):
                for m_raw, ci in zip(seg.masks.data, seg.boxes.cls.cpu().numpy()):
                    cname = seg.names[int(ci)]
                    if cname == "leaf_healthy":
                        continue
                    m_bin = cv2.resize(
                        m_raw.cpu().numpy().astype(np.uint8),
                        (MODEL_SIZE, MODEL_SIZE),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                    if m_bin.sum()/total < AREA_THRESH:
                        continue
                    stressed = True
                    mask_area += m_bin.sum()

            frac = mask_area/total
            tracks.append(Track(det, frac, stressed))

        # --- 7) Prune stale tracks
        tracks = [tr for tr in tracks if tr.misses <= MAX_MISSES]

        # --- 8) Annotate frame
        for tr in tracks:
            if not tr.matched:
                continue
            x1, y1, x2, y2 = map(int, tr.bbox)
            state = tr.state
            col   = BOX_COLOR[state]

            # Box + label
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            cv2.putText(frame,
                        f"{tr.id}:{state}",
                        (x1, y1 - 10),
                        FONT_LG, 0.8, col, 2, cv2.LINE_AA)

            # Severity bar only
            score = tr.smoothed
            bar_y = y2 + 4
            fill_w = int((x2 - x1) * score)
            cv2.rectangle(frame, (x1, bar_y), (x1 + fill_w, bar_y + 8), col, -1)
            cv2.putText(frame,
                        f"{int(score*100)}%",
                        (x1, bar_y + 25),
                        FONT_SM, 0.6, (255,255,255), 2, cv2.LINE_AA)

        # --- Timestamp in legend area
        elapsed = frame_idx / fps
        m = int(elapsed // 60); s = int(elapsed % 60)
        ts = f"{m:02d}:{s:02d}"
        cv2.putText(frame,
                    ts,
                    (10, LEGEND_HEIGHT - 10),
                    FONT_LG, 0.8, (0,0,0), 2, cv2.LINE_AA)

        out.write(frame)
        if frame_idx % 50 == 0:
            print(f"Processed frame {frame_idx}")

    cap.release()
    out.release()
    print("✅ Saved to:", OUTPUT_VIDEO)

if __name__ == "__main__":
    main()