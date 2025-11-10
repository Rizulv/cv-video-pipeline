# CV Video Pipeline

Computer vision pipeline for automated plant detection, tracking, and health assessment in agricultural settings. This toolkit processes video footage and images to identify individual plants, track their health status, and estimate yields.

## Features

- **Plant Detection & Counting**: Automated plant detection using YOLOv8 and Roboflow API
- **Health Assessment**: Real-time plant health monitoring with stress indicator segmentation
- **Video Processing**: Frame-by-frame analysis with object tracking
- **Yield Estimation**: Integration with Azure Functions for yield prediction
- **Batch Processing**: Process multiple images or video files efficiently

## Scripts Overview

### Core Detection Scripts

#### `annotation_automate.py`
Batch annotation tool for plant detection using Roboflow API.

**Features:**
- Processes directories of images
- Draws bounding boxes with confidence scores
- Configurable confidence thresholds
- Dynamic threshold adjustment based on mean confidence

**Configuration:**
```python
API_KEY = "your_roboflow_key"
MODEL_ID = "lettuce-plant-counting/1"
INPUT_DIR = "path/to/images"
OUTPUT_DIR = "path/to/output"
CONF_THRES = 0.3
```

#### `run_detection.py`
End-to-end video processing pipeline for tray-based plant detection.

**Features:**
- Extracts frames from zipped video packages
- Runs YOLOv8 detection with ByteTrack tracking
- Assigns unique plant IDs based on tray layout
- Generates annotated videos and CSV/JSON logs

**Usage:**
```bash
python run_detection.py <input.zip> <model.pt> <output_dir>
```

**Input Format:**
- ZIP file containing:
  - Video file (.mp4)
  - Metadata JSON with tray layout info

**Output:**
- Annotated video
- Detection logs (CSV & JSON)
- Plant IDs in format: `trayID-cXXX-pXX`

### Health Assessment

#### `health_annotation_v3.py`
Advanced plant health monitoring with stress detection.

**Features:**
- Real-time stress indicator segmentation
- Kalman filter-based tracking
- Color-coded health status visualization
- Temporal smoothing with voting mechanism
- Severity bar overlay

**Health Indicators:**
- Leaf necrosis (black)
- Leaf spot (purple)
- Leaf tipburn (pink)
- Leaf yellowing (yellow)

**Configuration:**
```python
INPUT_VIDEO = "path/to/video.mp4"
YOLO_WEIGHTS = "health_model.pt"
OUTPUT_VIDEO = "path/to/output.mp4"
CONF_THRES = 0.30
```

**Processing Pipeline:**
1. Detect plants using Roboflow API
2. Track plants using Kalman filters
3. Segment stress indicators with YOLOv8
4. Apply temporal voting (5 frames, 3 votes)
5. Render color-coded overlays and labels

### Utility Scripts

#### `demo_yield.py`
Demonstrates yield estimation API integration.

**Features:**
- Calls Azure Function endpoints for yield estimation
- Supports per-plant and bulk estimation modes
- Scales estimates by plant count

**API Endpoints:**
- `estimate_yield`: Per-plant yield based on growth curve
- `get_plant_metrics`: Bulk yield for multiple grow cycles

#### `test_one_image.py` / `test_one_image2.py`
Quick test scripts for single image inference.

## Installation

### Requirements

```bash
# Create virtual environment
python -m venv cvenv
source cvenv/bin/activate  # On Windows: cvenv\Scripts\activate

# Install dependencies
pip install ultralytics
pip install opencv-python
pip install numpy
pip install torch torchvision
pip install inference-sdk
pip install requests
```

### Models

The pipeline requires trained YOLOv8 models:
- `lettuce-plant-v1.pt`: Plant detection model
- `health_model_1.pt`: Health segmentation model

Download or train models separately and update script paths accordingly.

## Configuration

### Roboflow API Setup

1. Sign up at [Roboflow](https://roboflow.com/)
2. Obtain your API key
3. Update `API_KEY` in scripts

**Security Note:** Never commit API keys to version control. Use environment variables:
```python
import os
API_KEY = os.getenv("ROBOFLOW_API_KEY")
```

### Video Metadata Format

```json
{
  "tray_id": "tray488",
  "tray_layout": {
    "channels": [4, 5, 6],
    "plants_per_channel": 6,
    "side": "front"
  },
  "grow_cycle_info": {
    "variety_name": "Buttercrunch"
  },
  "video_info": {
    "fps": 30
  }
}
```

## Usage Examples

### Batch Image Annotation
```bash
python annotation_automate.py
```

### Process Video with Detection
```bash
python run_detection.py tray488_c004-006_front.zip lettuce-plant-v1.pt ./results
```

### Health Assessment on Video
```bash
python health_annotation_v3.py
```

### Test Yield Estimation
```bash
python demo_yield.py
```

## Output Formats

### Detection CSV
```csv
frame,plant_id,bbox,conf,channel,side
0,tray488-c004-p01,[x1 y1 x2 y2],0.95,4,front
```

### Detection JSON
```json
[
  {
    "frame": 0,
    "plant_id": "tray488-c004-p01",
    "bbox": [x1, y1, x2, y2],
    "conf": 0.95,
    "channel": 4,
    "side": "front"
  }
]
```

## Performance Notes

- **Frame Processing**: ~5-10 FPS on CPU, ~30-50 FPS on GPU
- **Tracking**: ByteTrack maintains identity across occlusions
- **Health Detection**: Kalman filtering reduces false positives
- **Memory**: Process videos in chunks for large files

## Troubleshooting

### Common Issues

**Issue:** Roboflow API rate limits
- **Solution:** Implement request throttling or use local YOLO models

**Issue:** Tracking ID switches
- **Solution:** Tune `IOU_THRESHOLD` in health_annotation scripts

**Issue:** GPU memory errors
- **Solution:** Reduce batch size or use CPU mode with `DEVICE="cpu"`

## License

This project is for agricultural research and development purposes.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [Roboflow](https://roboflow.com/)
