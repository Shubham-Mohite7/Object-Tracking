# Object Tracking (YOLOv8 + OpenCV)

Lightweight Python script for detecting and labeling objects in video using **YOLOv8n** (`ultralytics`) and **OpenCV** (`cv2`).

## Tracked Classes

`person`, `car`, `dog`, `cat`, `truck`, `bus`, `motorbike`

## Files

- `object_tracking_only.py` — Runs YOLOv8n inference frame-by-frame on a video, draws bounding boxes with class labels and saves the result
- `requirements.txt` — Python dependencies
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
   pip install -r requirements.txt
   ```
3. Run the script:
   ```bash
   python object_tracking_only.py
   ```

   This reads `video.mp4` and saves the result to `output.mp4`, replacing the existing file. Press `q` to stop early.

## Using Your Own Video

```bash
python object_tracking_only.py --source my_video.mp4 --output my_result.mp4 --weights yolov8n.pt
```

| Flag | Description | Default |
| --- | --- | --- |
| `--source` | Input video path | `video.mp4` |
| `--output` | Where to save the labelled video | `output.mp4` |
| `--weights` | YOLO weights path | `yolov8n.pt` |

## License

Licensed under the [MIT License](LICENSE).
