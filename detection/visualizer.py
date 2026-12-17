
import time
import cv2

from detection.config import DISPLAY_WIDTH


def visualize_frame(camera, frame, frame_result):

    camera_id = camera["id"]
    roi = camera["roi"]

    # ========================================================
    # 1. DRAW VEHICLE DETECTIONS INSIDE ROI
    # ========================================================

    for detection in frame_result["detections"]:

        if not detection["inside_roi"]:
            continue

        x1, y1, x2, y2 = detection["bbox"]

        class_name = detection["class_name"]
        confidence = detection["confidence"]
        track_id = detection["track_id"]

        if track_id is not None:
            label = f"{class_name} ID:{track_id} {confidence:.2f}"
            box_color = (0, 255, 0)
        else:
            label = f"{class_name} UNTRACKED {confidence:.2f}"
            box_color = (0, 0, 255)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            box_color,
            2
        )

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            box_color,
            2
        )

    # ========================================================
    # 2. DRAW ROI
    # ========================================================

    cv2.polylines(
        frame,
        [roi],
        isClosed=True,
        color=(0, 255, 255),
        thickness=2
    )

    # ========================================================
    # 3. CALCULATE PROCESSING FPS
    # ========================================================

    camera["processed_frames"] += 1

    current_time = time.perf_counter()
    elapsed = current_time - camera["fps_start"]

    if elapsed >= 1.0:

        camera["processing_fps"] = (
            camera["processed_frames"] / elapsed
        )

        camera["processed_frames"] = 0
        camera["fps_start"] = current_time

    # ========================================================
    # 4. DISPLAY CAMERA INFORMATION
    # ========================================================

    cv2.putText(
        frame,
        camera_id,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        (
            f"Vehicles: {frame_result['vehicle_count']}  "
            f"PCU: {frame_result['total_pcu']:.1f}"
        ),
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        (
            f"Longest track: "
            f"{frame_result['longest_track_duration']:.1f}s"
        ),
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Detection FPS: {camera['processing_fps']:.2f}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    # ========================================================
    # 5. RESIZE DISPLAY FRAME
    # ========================================================

    height, width = frame.shape[:2]

    display_height = int(
        height * DISPLAY_WIDTH / width
    )

    display_frame = cv2.resize(
        frame,
        (DISPLAY_WIDTH, display_height),
        interpolation=cv2.INTER_LINEAR
    )

    return display_frame
