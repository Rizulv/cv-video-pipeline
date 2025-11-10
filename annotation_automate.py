#!/usr/bin/env python3
"""
batch_annotate_rf.py

Run Roboflow Serverless inference on a directory of images, draw boxes + labels,
and save the results to an output directory. All paths, API key, and thresholds
are hard-coded—no command-line arguments needed.
"""

import os
import cv2
import numpy as np
from inference_sdk import InferenceHTTPClient

# ─────────────── USER SETTINGS ───────────────────────────
API_KEY    = os.getenv("ROBOFLOW_API_KEY", "your_roboflow_api_key_here")  # Set ROBOFLOW_API_KEY environment variable
API_URL    = "https://serverless.roboflow.com"
MODEL_ID   = "lettuce-plant-counting/1"

INPUT_DIR  = r"C:\Users\rizul\OneDrive\Desktop\data_iot_plant_zip_files\iot_ai_scripts\417\images"
OUTPUT_DIR = r"C:\Users\rizul\OneDrive\Desktop\cv-video-pipeline\annotation_results_417"

CONF_THRES = 0.3                              # static confidence threshold
DYNAMIC    = False                            # True to use per-image mean(confidences)
IMG_EXTS   = (".jpg", ".jpeg", ".png", ".bmp")  # file extensions to process
# ────────────────────────────────────────────────────────

client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

def annotate_image(img, preds, conf_thres, dynamic):
    """
    Given an image and a list of Roboflow predictions,
    filter by threshold, draw boxes & labels, and return:
      - the annotated image
      - number of boxes drawn
      - threshold used
    """
    scores = [p["confidence"] for p in preds]
    # choose threshold
    if dynamic and scores:
        th = float(np.mean(scores))
    else:
        th = conf_thres

    # filter
    keep = [p for p in preds if p["confidence"] >= th]

    vis = img.copy()
    for p in keep:
        x, y, bw, bh = p["x"], p["y"], p["width"], p["height"]
        x1, y1 = int(x - bw/2), int(y - bh/2)
        x2, y2 = int(x + bw/2), int(y + bh/2)

        conf = p["confidence"]
        cls  = p.get("class", "")
        label = f"{cls} {conf:.2f}" if cls else f"{conf:.2f}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis, label,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (0, 255, 0), 1, cv2.LINE_AA
        )

    return vis, len(keep), th

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    images = [
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(IMG_EXTS)
    ]

    for img_name in images:
        in_path  = os.path.join(INPUT_DIR, img_name)
        out_path = os.path.join(OUTPUT_DIR,   img_name)

        # skip missing/empty files
        if not os.path.isfile(in_path) or os.path.getsize(in_path) == 0:
            print(f"⚠️  Skipping: {in_path}")
            continue

        img = cv2.imread(in_path)
        if img is None:
            print(f"⚠️  Cannot decode: {in_path}")
            continue

        # run Roboflow inference
        resp  = client.infer(img, model_id=MODEL_ID)
        preds = resp.get("predictions", [])

        # annotate & save
        annotated, count, used_th = annotate_image(
            img, preds, CONF_THRES, DYNAMIC
        )
        cv2.imwrite(out_path, annotated)
        print(
            f"✅ {img_name}: {count} box(es), "
            f"threshold={used_th:.2f} → {out_path}"
        )

if __name__ == "__main__":
    main()
