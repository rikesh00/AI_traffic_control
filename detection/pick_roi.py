
import cv2
import json
import sys
import os
import numpy as np

# Usage:
# python detection/pick_roi.py lane3.mov roi_lane3.json

if len(sys.argv) < 3:
    print("Usage: python detection/pick_roi.py <video_path> <output_json>")
    sys.exit(1)

video = sys.argv[1]
out = sys.argv[2]

if not os.path.exists(video):
    raise SystemExit(f"Video not found: {video}")

cap = cv2.VideoCapture(video)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit(f"Cannot read video: {video}")

height, width = frame.shape[:2]
points = []

print(f"\nVideo: {video}")
print(f"Resolution: {width}x{height}")
print("\nControls:")
print("LEFT CLICK = Add point")
print("U = Undo")
print("S = Save")
print("Q = Quit")

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])

cv2.namedWindow("ROI Selector", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("ROI Selector", click)

while True:

    display = frame.copy()

    if len(points) >= 3:
        polygon = np.array(points, dtype=np.int32)

        overlay = display.copy()
        cv2.fillPoly(overlay, [polygon], (0, 255, 0))

        display = cv2.addWeighted(
            overlay, 0.25, display, 0.75, 0
        )

        cv2.polylines(
            display, [polygon], True, (0, 255, 255), 3
        )

    elif len(points) > 1:
        cv2.polylines(
            display,
            [np.array(points, dtype=np.int32)],
            False,
            (0, 255, 255),
            2
        )

    for i, point in enumerate(points):
        cv2.circle(display, tuple(point), 6, (0, 0, 255), -1)

        cv2.putText(
            display,
            str(i + 1),
            (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    cv2.rectangle(display, (0, 0), (width, 85), (0, 0, 0), -1)

    cv2.putText(
        display,
        f"Video: {os.path.basename(video)}",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Points: {len(points)} | Click: Add | U: Undo | S: Save | Q: Quit",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.imshow("ROI Selector", display)

    key = cv2.waitKey(30) & 0xFF

    if key == ord("u"):
        if points:
            points.pop()
            print("Last point removed.")

    elif key == ord("s"):

        if len(points) < 3:
            print("ERROR: Select at least 3 points.")
            continue

        polygon = np.array(points, dtype=np.int32)

        if not cv2.isContourConvex(polygon):
            print("WARNING: ROI is not convex. Check your polygon carefully.")

        if os.path.exists(out):
            print(f"ERROR: {out} already exists.")
            print("Choose another output filename to avoid overwriting.")
            continue

        with open(out, "w") as file:
            json.dump(points, file, indent=4)

        print(f"\nROI successfully saved: {out}")
        print(f"Selected points: {len(points)}")
        print(points)
        break

    elif key == ord("q"):
        print("ROI selection cancelled.")
        break

cv2.destroyAllWindows()
