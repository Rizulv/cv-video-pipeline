#!/usr/bin/env python3
"""
health_annotation.py

Detect lettuce plants with Roboflow-Serverless,
segment healthy vs. stressed tissue with YOLOv8-seg,
label each stress type, track plant IDs for consistent state,
and slow down output video.
"""

import os
import cv2
import numpy as np
import torch
from inference_sdk import InferenceHTTPClient
from ultralytics import YOLO

# ─────────────── USER SETTINGS ───────────────────────────
API_KEY      = os.getenv("ROBOFLOW_API_KEY", "your_roboflow_api_key_here")  # Set ROBOFLOW_API_KEY environment variable
API_URL      = "https://serverless.roboflow.com"
MODEL_ID     = "lettuce-plant-counting/1"

INPUT_VIDEO  = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\test_video_l2r.mp4"
YOLO_WEIGHTS = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\health_model_1.pt"
OUTPUT_VIDEO = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\health_outputs\test_video_annotated_l2r_v1.mp4"


CONF_THRES   = 0.30
DEVICE       = "cpu"  # or "cuda:0"
# Slow-down factor: 2.0 = half speed, 0.5 = double speed
SLOW_FACTOR  = 2.0

# ───────────── COLOR & BOX SETTINGS ──────────────────────
# BGR colours for each stress type
STRESS_COLORS = {
    "leaf_necrotic":  (  0,   0,   0),  # black
    "leaf_spot":      (128,   0, 128),  # purple
    "leaf_tipburn":   (255,   0, 255),  # pink
    "leaf_yellowing": (  0, 255, 255),  # yellow
}
STRESSED_BOX_COLOR = (0, 0, 255)  # red
HEALTHY_BOX_COLOR  = (0, 255, 0)  # green

# ───────────── SIMPLE IOU TRACKER SETUP ─────────────────
IOU_THRESHOLD = 0.4

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / float(areaA + areaB - inter) if (areaA+areaB-inter) > 0 else 0

# global state for tracker
plant_states = {}       # plant_id -> {'box':[x1,y1,x2,y2], 'state':"Healthy"/"Stressed"}
plant_id_counter = 0

def main():
    global plant_states, plant_id_counter

    # 1) Roboflow detector
    rf = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

    # 2) YOLOv8-seg model
    seg_model = YOLO(YOLO_WEIGHTS)
    seg_model.model.to(torch.device(DEVICE))

    # 3) Video I/O
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {INPUT_VIDEO}")

    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0

    os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps/SLOW_FACTOR, (w, h))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # ── 1) detect plants
        preds = rf.infer(frame, model_id=MODEL_ID).get("predictions", [])
        plants = [p for p in preds if p["confidence"] >= CONF_THRES]

        new_states = {}

        for p in plants:
            cx, cy, bw, bh = p["x"], p["y"], p["width"], p["height"]
            x1 = max(0, int(cx - bw/2))
            y1 = max(0, int(cy - bh/2))
            x2 = min(w, int(cx + bw/2))
            y2 = min(h, int(cy + bh/2))
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # ── 2) segment stresses inside ROI
            seg_res = seg_model.predict(roi, verbose=False, device=DEVICE)[0]
            overlay = roi.copy()
            stressed = False

            if seg_res.masks is not None and len(seg_res.boxes):
                masks    = seg_res.masks.data
                cls_idxs = seg_res.boxes.cls.cpu().numpy()
                names    = seg_res.names

                for m_raw, ci in zip(masks, cls_idxs):
                    cname = names[int(ci)]
                    if cname == "leaf_healthy":
                        continue
                    stressed = True

                    # get colour, resize mask to ROI
                    colour   = STRESS_COLORS.get(cname, (0,0,255))
                    mask_raw = m_raw.cpu().numpy().astype(np.uint8)
                    mask_roi = cv2.resize(mask_raw, (roi.shape[1], roi.shape[0]),
                                          interpolation=cv2.INTER_NEAREST).astype(bool)

                    # overlay colour
                    col_arr = np.array(colour, dtype=np.uint8).reshape(1,1,3)
                    overlay[mask_roi] = (0.5*overlay[mask_roi] + 0.5*col_arr).astype(np.uint8)

                    # label each segment with its short name
                    ys, xs = np.where(mask_roi)
                    if len(xs) and len(ys):
                        cx_seg = int(xs.mean())
                        cy_seg = int(ys.mean())
                        label  = cname.split('_')[1]  # e.g. "spot", "tipburn"
                        cv2.putText(overlay, label,
                                    (cx_seg, cy_seg),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)

            # place overlay back into frame
            frame[y1:y2, x1:x2] = overlay

            # ── 3) IoU tracking for consistent plant IDs & states
            matched_id = None
            best_iou   = IOU_THRESHOLD
            for pid, prev in plant_states.items():
                val = iou([x1,y1,x2,y2], prev['box'])
                if val > best_iou:
                    best_iou   = val
                    matched_id = pid

            status = "Stressed" if stressed else "Healthy"

            if matched_id is not None:
                new_states[matched_id] = {'box':[x1,y1,x2,y2], 'state':status}
                draw_id = matched_id
            else:
                plant_id_counter += 1
                new_states[plant_id_counter] = {'box':[x1,y1,x2,y2], 'state':status}
                draw_id = plant_id_counter

            # ── 4) draw outer box + label
            box_col = STRESSED_BOX_COLOR if status=="Stressed" else HEALTHY_BOX_COLOR
            cv2.rectangle(frame, (x1,y1), (x2,y2), box_col, 2)
            cv2.putText(frame,
                        f"{draw_id}:{status}",
                        (x1, max(0, y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_col, 2, cv2.LINE_AA)

        # update for next frame
        plant_states = new_states

        out.write(frame)
        if frame_idx % 50 == 0:
            print(f"Processed frame {frame_idx}")

    cap.release()
    out.release()
    print("✅ Done — saved to:", OUTPUT_VIDEO)


if __name__ == "__main__":
    main()
