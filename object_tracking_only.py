import argparse
import sys

import cv2
from ultralytics import YOLO

# Classes we want to track
TRACK_CLASSES = ["person", "car", "dog", "cat", "truck", "bus", "motorbike"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect and label objects in a video using YOLOv8 and OpenCV."
    )
    parser.add_argument(
        "--source", default="video.mp4",
        help="path to the input video (default: %(default)s)",
    )
    parser.add_argument(
        "--output", default="output.mp4",
        help="path to save the labelled video (default: %(default)s)",
    )
    parser.add_argument(
        "--weights", default="yolov8n.pt",
        help="path to the YOLO weights (default: %(default)s)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Open the input video
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        sys.exit(f"Error: Could not open video: {args.source}")

    # Create the output video with the same size and speed as the input
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        sys.exit(f"Error: Could not create output video: {args.output}")

    # Load YOLOv8 model
    model = YOLO(args.weights)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detection
        results = model(frame, verbose=False)

        # Loop through detected boxes
        for box, cls in zip(results[0].boxes.xyxy, results[0].boxes.cls):
            label = results[0].names[int(cls)]
            if label.lower() in TRACK_CLASSES:
                x1, y1, x2, y2 = map(int, box)
                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                # Draw label
                cv2.putText(frame, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Save and show frame
        writer.write(frame)
        cv2.imshow("Object Tracking", frame)

        # Stop with Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
