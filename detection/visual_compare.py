
import os
import json
import cv2
import numpy as np
from ultralytics import YOLO

VIDEO = "balkumari.mp4"
MODEL = "yolo11s.pt"

IMAGE_SIZES = [640, 960, 1280]
CLASSES = [2, 3, 5, 7]

# Sample indices from the every-other-frame sequence.
SELECTED_INDICES = [10, 30, 50, 70, 90]

OUTPUT_DIR = "runs/quality_review"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load ROI
with open("roi_balkumari.json", "r") as f:
    roi = np.array(json.load(f), dtype=np.int32)

model = YOLO(MODEL)

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise SystemExit(f"Cannot open {VIDEO}")

selected_frames = {}
frame_no = 0
sample_index = 0

print("Extracting comparison frames...")

while True:
    ok, frame = cap.read()

    if not ok:
        break

    frame_no += 1

    if frame_no % 2 == 0:
        continue

    if sample_index in SELECTED_INDICES:
        selected_frames[sample_index] = frame.copy()

    sample_index += 1

cap.release()

print("Frames extracted:", len(selected_frames))

for index, frame in selected_frames.items():

    comparisons = []

    for image_size in IMAGE_SIZES:

        result = model.predict(
            source=frame,
            imgsz=image_size,
            conf=0.1,
            iou=0.6,
            classes=CLASSES,
            device=0,
            verbose=False
        )[0]

        # Draw YOLO detections.
        annotated = result.plot()

        # Draw the same ROI on each image.
        cv2.polylines(
            annotated,
            [roi],
            True,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"Image size: {image_size}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        comparisons.append(annotated)

    # Arrange the three images horizontally.
    montage = np.hstack(comparisons)

    output_path = os.path.join(
        OUTPUT_DIR,
        f"comparison_{index}.jpg"
    )

    cv2.imwrite(output_path, montage)

    print("Saved:", output_path)

print("\nVisual comparison completed.")
