import cv2, json, sys
import numpy as np

video = sys.argv[1] if len(sys.argv) > 1 else "balkumari.mp4"
out = sys.argv[2] if len(sys.argv) > 2 else "roi_balkumari.json"

cap = cv2.VideoCapture(video)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit(f"Cannot read {video}")

points = []
def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])

cv2.namedWindow("pick ROI", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("pick ROI", click)

while True:
    img = frame.copy()
    for p in points:
        cv2.circle(img, tuple(p), 6, (0, 0, 255), -1)
    if len(points) > 1:
        cv2.polylines(img, [np.array(points, dtype=np.int32)], len(points) > 2, (0, 255, 255), 2)
    cv2.putText(img, "click corners | u=undo  s=save  q=quit", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("pick ROI", img)
    key = cv2.waitKey(30) & 0xFF
    if key == ord("u") and points:
        points.pop()
    elif key == ord("s") and len(points) >= 3:
        json.dump(points, open(out, "w"))
        print("Saved", out, points)
        break
    elif key == ord("q"):
        break
cv2.destroyAllWindows()