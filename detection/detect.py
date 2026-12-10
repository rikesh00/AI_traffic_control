
import json

import cv2
import numpy as np
from ultralytics import YOLO

VIDEO = "balkumari.mp4"

with open("roi_balkumari.json", "r") as f:
    ROI = np.array(json.load(f), dtype=np.int32)

# COCO class IDs: car, motorcycle, bus, truck
PCU = {2: 1.0, 3: 0.5, 5: 3.0, 7: 3.0}

model = YOLO("yolo11s.pt")
cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise SystemExit(f"Cannot open {VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
first_seen = {}
frame_no = 0

while True:
    ok, frame = cap.read()

    if not ok:
        break

    frame_no += 1

    # Process every second frame
    if frame_no % 2 == 0:
        continue

    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=list(PCU),
        imgsz=640,
        conf=0.1,
        iou=0.6,
        verbose=False
    )[0]

    count = 0
    score = 0.0
    longest_wait = 0.0

    # Get tracking IDs, or None if detections have no IDs
    if result.boxes.id is not None:
        track_ids = result.boxes.id.int().tolist()
    else:
        track_ids = [None] * len(result.boxes)

    # Process every detected vehicle
    for box, tid, cls in zip(
        result.boxes.xyxy.tolist(),
        track_ids,
        result.boxes.cls.int().tolist()
    ):
        x1, y1, x2, y2 = map(int, box)

        foot = (float((x1 + x2) / 2), float(y2))

        if cv2.pointPolygonTest(ROI, foot, False) < 0:
            continue

        count += 1
        score += PCU[cls]

        if tid is not None:
            first_seen.setdefault(tid, frame_no)
            wait = (frame_no - first_seen[tid]) / fps
            longest_wait = max(longest_wait, wait)

            label = f"{model.names[cls]} ID:{tid}"
            color = (0, 255, 0)
        else:
            label = f"{model.names[cls]} UNTRACKED"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1
        )

    cv2.polylines(frame, [ROI], True, (0, 255, 255), 2)

    cv2.putText(
        frame,
        f"Count: {count}  PCU: {score:.1f}  Max wait: {longest_wait:.0f}s",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    cv2.imshow("Balkumari - Vehicle Tracking", frame)

    # Preserve approximately original playback speed
    delay = max(1, int(1000 / (fps / 2)))

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
