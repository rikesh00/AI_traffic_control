import json

import cv2
import numpy as np
from ultralytics import YOLO

VIDEO = "balkumari.mp4"
ROI = np.array(json.load(open("roi_balkumari.json")), dtype=np.int32)
# class id -> weight (placeholders): car, motorcycle, bus, truck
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
    if frame_no % 2 == 0:
        continue

    result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                         classes=list(PCU), imgsz=960, conf=0.1, iou=0.6,
                         verbose=False)[0]
    count, score, longest_wait = 0, 0.0, 0.0

    if result.boxes.id is not None:
        for box, tid, cls in zip(result.boxes.xyxy.tolist(),
                                 result.boxes.id.int().tolist(),
                                 result.boxes.cls.int().tolist()):
            x1, y1, x2, y2 = map(int, box)
            foot = (float((x1 + x2) / 2), float(y2))
            if cv2.pointPolygonTest(ROI, foot, False) < 0:
                continue
            first_seen.setdefault(tid, frame_no)
            wait = (frame_no - first_seen[tid]) / fps
            count += 1
            score += PCU[cls]
            longest_wait = max(longest_wait, wait)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{model.names[cls]} #{tid} {wait:.0f}s", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.polylines(frame, [ROI], True, (0, 255, 255), 2)
    cv2.putText(frame, f"count {count}  PCU {score:.1f}  max wait {longest_wait:.0f}s",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.imshow("balkumari", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()