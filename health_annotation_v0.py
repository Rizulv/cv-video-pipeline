#!/usr/bin/env python3
"""
health_annotation.py

Detect lettuce plants with Roboflow-Serverless, then segment healthy vs. stressed
tissue with YOLOv8-seg.  Each stress class gets its own mask colour.
"""

import os, cv2, numpy as np, torch
from inference_sdk import InferenceHTTPClient
from ultralytics import YOLO

# ─────────────── USER SETTINGS ───────────────────────────
API_KEY      = os.getenv("ROBOFLOW_API_KEY", "your_roboflow_api_key_here")  # Set ROBOFLOW_API_KEY environment variable
API_URL      = "https://serverless.roboflow.com"
MODEL_ID     = "lettuce-plant-counting/1"

INPUT_VIDEO  = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\test_video_l2r.mp4"
YOLO_WEIGHTS = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\health_model_1.pt"
OUTPUT_VIDEO = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\health_outputs\test_video_annotated_l2r.mp4"

CONF_THRES   = 0.30
DEVICE       = "cpu"           # "cpu", "cuda:0", etc.

STRESS_COLORS = {              # BGR
    "leaf_necrotic":  (128,   0, 128),   # purple
    "leaf_spot":      (  0, 255, 255),   # yellow
    "leaf_tipburn":   (255, 255,   0),   # cyan
    "leaf_yellowing": (  0, 165, 255),   # orange
}
# ──────────────────────────────────────────────────────────


def main() -> None:
    # 1) Roboflow object-detection client
    rf = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

    # 2) YOLOv8 segmentation model
    seg_model = YOLO(YOLO_WEIGHTS)               # no device kw-arg
    seg_model.model.to(torch.device(DEVICE))     # move the underlying torch model

    # 3) Video I/O
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise FileNotFoundError(INPUT_VIDEO)

    w, h = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps  = cap.get(cv2.CAP_PROP_FPS) or 30.0

    os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # ── 1. detect plants (Roboflow)
        preds = rf.infer(frame, model_id=MODEL_ID).get("predictions", [])
        plants = [p for p in preds if p["confidence"] >= CONF_THRES]

        for p in plants:
            cx, cy, bw, bh = p["x"], p["y"], p["width"], p["height"]
            x1, y1 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2))
            x2, y2 = min(w, int(cx + bw / 2)), min(h, int(cy + bh / 2))
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # ── 2. segment stresses (YOLOv8-seg)
            # ── 2) Segment stresses (YOLOv8-seg)
            seg_res = seg_model.predict(roi, verbose=False, device=DEVICE)[0]

            if seg_res.masks is None or len(seg_res.boxes) == 0:
                stressed = False  # draw only the green outer box later
            else:
                masks    = seg_res.masks.data            # (N,640,640) float32 on CUDA/CPU
                cls_idxs = seg_res.boxes.cls.cpu().numpy()
                names    = seg_res.names

                overlay  = roi.copy()
                stressed = False

                for m, ci in zip(masks, cls_idxs):
                    cname = names[int(ci)]
                    if cname == "leaf_healthy":
                        continue

                    stressed = True
                    colour   = STRESS_COLORS.get(cname, (0, 0, 255))

                    # ---- resize mask to ROI size ----
                    mask_raw = m.cpu().numpy().astype(np.uint8)
                    mask_roi = cv2.resize(mask_raw,
                                        (roi.shape[1], roi.shape[0]),
                                        interpolation=cv2.INTER_NEAREST).astype(bool)

                    # ---- overlay colour ----
                    col_arr = np.array(colour, dtype=np.uint8).reshape(1, 1, 3)
                    overlay[mask_roi] = (0.5 * overlay[mask_roi] + 0.5 * col_arr).astype(np.uint8)

                # replace ROI in the frame
                frame[y1:y2, x1:x2] = overlay

            # ── 3) Draw outer bounding-box + status text
            box_col = (0, 0, 255) if stressed else (0, 255, 0)
            label   = "Stressed" if stressed else "Healthy"
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 2)
            cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_col, 2, cv2.LINE_AA)


        out.write(frame)
        if frame_idx % 50 == 0:
            print(f"Processed frame {frame_idx}")

    cap.release()
    out.release()
    print("✅ Finished!  Saved to:", OUTPUT_VIDEO)


if __name__ == "__main__":
    main()
