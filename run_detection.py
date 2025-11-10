#!/usr/bin/env python3
import os
import sys
import json
import zipfile
import tempfile
import csv

import cv2
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from torch.nn.modules.container import Sequential



torch.serialization.add_safe_globals([DetectionModel, Sequential])

def load_and_unpack(zip_path, work_dir):
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(work_dir)
    files = os.listdir(work_dir)
    meta = next(f for f in files if f.endswith("_metadata.json"))
    video = next(f for f in files if f.endswith(".mp4"))
    return os.path.join(work_dir, meta), os.path.join(work_dir, video)

def read_metadata(meta_path):
    with open(meta_path) as f:
        return json.load(f)

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

def annotate_and_write(frames, tracks_per_frame, meta, out_video_path):
    h, w = frames[0].shape[:2]
    fps = meta["video_info"]["fps"]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_video_path, fourcc, fps, (w, h))

    variety = meta["grow_cycle_info"]["variety_name"]
    for idx, frame in enumerate(frames):
        for t in tracks_per_frame[idx]:
            x1, y1, x2, y2 = map(int, t["bbox"])
            label = f"{t['plant_id']} | {variety}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        out.write(frame)
    out.release()

def save_logs(tracks_per_frame, out_prefix):
    # JSON log
    with open(f"{out_prefix}.json", "w") as f:
        json.dump(tracks_per_frame, f, indent=2)
    # CSV log
    fieldnames = ["frame", "plant_id", "bbox", "conf", "channel", "side"]
    with open(f"{out_prefix}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for frame_data in tracks_per_frame:
            for rec in frame_data:
                writer.writerow(rec)

def run(zip_path, model_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        # 1) Unpack
        meta_path, video_path = load_and_unpack(zip_path, tmp)
        meta = read_metadata(meta_path)

        # 2) Extract frames
        frames = extract_frames(video_path)

        # 3) Load YOLOv8 model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = YOLO(model_path)

        # 4) Detection & tracking using built-in tracker
        #    persist=True keeps tracker state across frames
        tracks_log = []
        layout    = meta["tray_layout"]
        channels  = layout["channels"]
        ppc       = layout["plants_per_channel"]
        side      = layout["side"]

        for idx, frame in enumerate(frames):
            # model.track returns a list; take [0] for this frame
            res = model.track(
                source=frame,
                tracker="bytetrack.yaml",
                imgsz=640,
                conf=0.5,
                persist=True,
                stream=False
            )[0]

            # collect raw detections
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()

            # sort by X-centroid so we assign left→right
            dets = list(zip(boxes, confs))
            dets.sort(key=lambda bc: (bc[0][0] + bc[0][2]) / 2)

            recs = []
            for i, (bbox, conf) in enumerate(dets):
                ch_idx    = i // ppc
                plant_idx = (i % ppc) + 1
                ch_id     = channels[ch_idx]
                pid       = f"{meta['tray_id']}-c{ch_id:03d}-p{plant_idx:02d}"
                recs.append({
                    "frame":   idx,
                    "plant_id": pid,
                    "bbox":     bbox.tolist(),
                    "conf":     float(conf),
                    "channel":  ch_id,
                    "side":     side
                })
            tracks_log.append(recs)

        # 5) Annotate & write output video
        base     = os.path.splitext(os.path.basename(zip_path))[0]
        out_vid  = os.path.join(output_dir, f"{base}_annotated.mp4")
        annotate_and_write(frames, tracks_log, meta, out_vid)

        # 6) Save logs
        out_pref = os.path.join(output_dir, f"{base}_detections")
        save_logs(tracks_log, out_pref)

    print(f"✅ Done. Outputs saved to: {output_dir}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python run_detection.py <input.zip> <model.pt> <output_dir>")
        sys.exit(1)
    _, zip_path, model_path, output_dir = sys.argv
    run(zip_path, model_path, output_dir)
