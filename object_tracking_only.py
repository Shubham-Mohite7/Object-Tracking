from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Video file
video_path = "video.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Classes we want to track
TRACK_CLASSES = ["person", "car", "dog", "cat", "truck", "bus", "motorbike"]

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

    # Show frame
    cv2.imshow("Object Tracking", frame)

    # Stop with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
