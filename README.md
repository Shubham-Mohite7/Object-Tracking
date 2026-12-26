# Object Tracking (YOLOv8 + OpenCV)

Lightweight Python script for detecting and labeling objects in video using **YOLOv8n** (`ultralytics`) and **OpenCV** (`cv2`).

## Tracked Classes

`person`, `car`, `dog`, `cat`, `truck`, `bus`, `motorbike`

## Files

- `object_tracking_only.py` — Runs YOLOv8n inference frame-by-frame on `video.mp4` and draws bounding boxes with class labels
- `yolov8n.pt` — Pretrained YOLOv8n weights
- `video.mp4` — Sample input video
- `output.mp4`, `output_traffic.mp4` — Sample output videos

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/Shubham-Mohite7/Object-Tracking.git
   cd Object-Tracking
   ```
2. Install dependencies:
   ```bash
   pip install ultralytics opencv-python
   ```
3. Run the script:
   ```bash
   python object_tracking_only.py
   ```

## License

Licensed under the [MIT License](LICENSE).
