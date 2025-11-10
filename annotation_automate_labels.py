#!/usr/bin/env python3
"""
batch_annotate_rf_with_labels.py

Run Roboflow Serverless inference on a directory of images,
clamp invalid boxes, draw boxes + labels, save annotated images,
and emit YOLO-format .txt labels for Roboflow upload.
"""

import os
import cv2
import numpy as np
from inference_sdk import InferenceHTTPClient

# ─────────────── USER SETTINGS ───────────────────────────
API_KEY    = os.getenv("ROBOFLOW_API_KEY", "your_roboflow_api_key_here")  # Set ROBOFLOW_API_KEY environment variable
API_URL    = "https://serverless.roboflow.com"
MODEL_ID   = "lettuce-plant-counting/1"

INPUT_DIR   = r"C:\Users\rizul\OneDrive\Desktop\data_iot_plant_zip_files\iot_ai_scripts\417\images"
OUTPUT_DIR  = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\annotation_results_417"
LABEL_DIR   = os.path.join(OUTPUT_DIR, "labels")
IMAGE_OUT   = os.path.join(OUTPUT_DIR, "images")

CONF_THRES  = 0.3                              # static confidence threshold
DYNAMIC     = False                            # True to use per-image mean(confidences)
IMG_EXTS    = (".jpg", ".jpeg", ".png", ".bmp")  
# ────────────────────────────────────────────────────────

# init Roboflow client
client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

def clamp_box(x1, y1, x2, y2, W, H):
    """Clamp coords to [0,W]×[0,H], return None if degenerate."""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2

def main():
    # make sure output dirs exist
    os.makedirs(LABEL_DIR, exist_ok=True)
    os.makedirs(IMAGE_OUT,  exist_ok=True)

    # gather images
    images = [
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(IMG_EXTS)
    ]

    for img_name in images:
        in_path  = os.path.join(INPUT_DIR,  img_name)
        out_img  = os.path.join(IMAGE_OUT,  img_name)
        out_lbl  = os.path.join(LABEL_DIR,  os.path.splitext(img_name)[0] + ".txt")

        # skip bad files
        if not os.path.isfile(in_path) or os.path.getsize(in_path)==0:
            print(f"⚠️ Skipping empty/missing: {img_name}")
            continue

        img = cv2.imread(in_path)
        if img is None:
            print(f"⚠️ Cannot decode: {img_name}")
            continue

        H, W = img.shape[:2]

        # 1) run inference
        resp  = client.infer(img, model_id=MODEL_ID)
        preds = resp.get("predictions", [])

        # 2) choose threshold
        scores = [p["confidence"] for p in preds]
        th = float(np.mean(scores)) if (DYNAMIC and scores) else CONF_THRES

        # 3) open label file
        with open(out_lbl, "w") as lf:
            vis = img.copy()

            for p in preds:
                conf = p["confidence"]
                if conf < th:
                    continue

                # raw box center+size
                x, y, bw, bh = p["x"], p["y"], p["width"], p["height"]
                x1, y1 = x - bw/2, y - bh/2
                x2, y2 = x + bw/2, y + bh/2

                clamped = clamp_box(x1, y1, x2, y2, W, H)
                if clamped is None:
                    # skip invalid boxes
                    continue
                x1c, y1c, x2c, y2c = clamped

                # write YOLO-format: class=0 (plant), normalized cx,cy,w,h
                cx = ((x1c+x2c)/2) / W
                cy = ((y1c+y2c)/2) / H
                nw = (x2c - x1c) / W
                nh = (y2c - y1c) / H
                lf.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

                # draw on preview
                cv2.rectangle(vis,
                              (int(x1c), int(y1c)),
                              (int(x2c), int(y2c)),
                              (0,255,0), 2)
                cv2.putText(vis,
                            "plant",
                            (int(x1c), max(0,int(y1c)-5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0,255,0), 1, cv2.LINE_AA)

        # 4) save annotated image
        cv2.imwrite(out_img, vis)

        print(f"✅ {img_name}: saved image + labels (thr={th:.2f})")

if __name__ == "__main__":
    main()
