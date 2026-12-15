
import json
import time
import threading
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "yolo11s.pt"

CONFIG_PATHS = [
    PROJECT_ROOT / "configs" / "intersection_1.json",
    PROJECT_ROOT / "configs" / "intersection_2.json",
    PROJECT_ROOT / "configs" / "intersection_3.json",
]

# COCO vehicle classes:
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

PCU = {
    2: 1.0,
    3: 0.5,
    5: 3.0,
    7: 3.0,
}

# YOLO settings
IMAGE_SIZE = 640
CONFIDENCE = 0.10
IOU_THRESHOLD = 0.60
MAX_DETECTIONS = 100

# Display settings
DISPLAY_WIDTH = 960

# Camera reading settings
DEFAULT_FPS = 30.0


# ============================================================
# 2. LOAD AND VALIDATE CAMERA CONFIGURATION
# ============================================================

def load_camera_config(config_path):

    with open(config_path, "r") as file:
        config = json.load(file)

    required = [
        "intersection_id",
        "video_path",
        "roi_path",
        "lane_id",
    ]

    for key in required:
        if key not in config:
            raise ValueError(
                f"Missing '{key}' in {config_path.name}"
            )

    video_path = PROJECT_ROOT / config["video_path"]
    roi_path = PROJECT_ROOT / config["roi_path"]

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not roi_path.is_file():
        raise FileNotFoundError(
            f"ROI file not found: {roi_path}"
        )

    with open(roi_path, "r") as file:
        roi_data = json.load(file)

    roi_float = np.asarray(roi_data, dtype=np.float64)

    if (
        roi_float.ndim != 2
        or roi_float.shape[1] != 2
        or len(roi_float) < 3
        or not np.all(np.isfinite(roi_float))
        or not np.all(roi_float == np.floor(roi_float))
    ):
        raise ValueError(
            f"Invalid ROI coordinates: {roi_path}"
        )

    roi = roi_float.astype(np.int32)

    return {
        "id": config["intersection_id"],
        "lane_id": config["lane_id"],
        "video_path": video_path,
        "roi": roi,
    }


# ============================================================
# 3. INITIALIZE CAMERA OBJECTS
# ============================================================

def initialize_cameras():

    cameras = {}

    try:

        for config_path in CONFIG_PATHS:

            config = load_camera_config(config_path)

            camera_id = config["id"]

            if camera_id in cameras:
                raise ValueError(
                    f"Duplicate camera ID: {camera_id}"
                )

            capture = cv2.VideoCapture(
                str(config["video_path"])
            )

            if not capture.isOpened():
                capture.release()

                raise ValueError(
                    f"Could not open video: {config['video_path']}"
                )

            source_fps = capture.get(cv2.CAP_PROP_FPS)

            if source_fps <= 0:
                source_fps = DEFAULT_FPS

            width = int(
                capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            roi = config["roi"]

            # Ensure the ROI belongs to this video's dimensions.
            if (
                np.any(roi[:, 0] < 0)
                or np.any(roi[:, 0] >= width)
                or np.any(roi[:, 1] < 0)
                or np.any(roi[:, 1] >= height)
            ):
                capture.release()

                raise ValueError(
                    f"ROI coordinates exceed frame dimensions "
                    f"for {camera_id}: {width}x{height}"
                )

            print(f"\nInitializing {camera_id}")
            print(f"Video: {config['video_path'].name}")
            print(f"Resolution: {width}x{height}")
            print(f"Source FPS: {source_fps:.2f}")

            # One model instance per camera.
            # This keeps each camera's ByteTrack state independent.
            model = YOLO(str(MODEL_PATH))

            cameras[camera_id] = {
                **config,

                "capture": capture,
                "source_fps": source_fps,

                "model": model,

                # Latest-frame buffer
                "latest_frame": None,
                "latest_sequence": 0,
                "last_processed_sequence": 0,

                # Thread synchronization
                "lock": threading.Lock(),
                "reader_thread": None,

                # Reader status
                "reader_finished": False,
                "reader_error": None,

                # Processing statistics
                "processed_frames": 0,
                "fps_start": time.perf_counter(),
                "processing_fps": 0.0,

                # Video timeline
                "first_seen": {},

                "active": True,
            }

            print(f"{camera_id} initialized.")

    except Exception:

        for camera in cameras.values():
            camera["capture"].release()

        raise

    return cameras


# ============================================================
# 4. INDEPENDENT VIDEO READER THREAD
# ============================================================

def video_reader(camera, stop_event):

    capture = camera["capture"]

    source_fps = camera["source_fps"]

    frame_interval = 1.0 / source_fps

    next_frame_time = time.perf_counter()

    try:

        while not stop_event.is_set():

            success, frame = capture.read()

            if not success:
                break

            with camera["lock"]:

                camera["latest_frame"] = frame

                camera["latest_sequence"] += 1

            # Pace reading at the video's original FPS.
            next_frame_time += frame_interval

            remaining = (
                next_frame_time - time.perf_counter()
            )

            if remaining > 0:

                stop_event.wait(remaining)

            else:

                # If decoding itself falls behind,
                # reset the schedule instead of accumulating delay.
                next_frame_time = time.perf_counter()

    except Exception as error:

        camera["reader_error"] = str(error)

    finally:

        with camera["lock"]:
            camera["reader_finished"] = True

        print(f"\nReader finished: {camera['id']}")


# ============================================================
# 5. START ALL VIDEO READERS
# ============================================================

def start_video_readers(cameras, stop_event):

    for camera in cameras.values():

        thread = threading.Thread(
            target=video_reader,
            args=(camera, stop_event),
            name=f"Reader-{camera['id']}",
            daemon=True,
        )

        camera["reader_thread"] = thread

        thread.start()

    print("\nAll video readers started.")


# ============================================================
# 6. GET THE LATEST AVAILABLE FRAME
# ============================================================

def get_latest_frame(camera):

    with camera["lock"]:

        if camera["latest_frame"] is None:
            return None, camera["latest_sequence"]

        if (
            camera["latest_sequence"]
            <= camera["last_processed_sequence"]
        ):
            return None, camera["latest_sequence"]

        # Copy the frame so drawing cannot modify
        # the frame stored by the reader thread.
        frame = camera["latest_frame"].copy()

        sequence = camera["latest_sequence"]

        camera["last_processed_sequence"] = sequence

    return frame, sequence


# ============================================================
# 7. PROCESS ONE CAMERA FRAME
# ============================================================

def process_camera_frame(camera, frame, sequence):

    camera_id = camera["id"]

    roi = camera["roi"]

    model = camera["model"]

    # Video time is based on the original frame sequence.
    video_time = (
        sequence - 1
    ) / camera["source_fps"]

    # YOLO detection and independent ByteTrack tracking.
    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=list(PCU.keys()),
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        max_det=MAX_DETECTIONS,
        device=0,
        verbose=False,
    )[0]

    vehicle_count = 0

    total_pcu = 0.0

    longest_track_duration = 0.0

    boxes = result.boxes

    if boxes is not None and len(boxes) > 0:

        coordinates = boxes.xyxy.cpu().tolist()

        classes = boxes.cls.int().cpu().tolist()

        confidences = boxes.conf.cpu().tolist()

        if boxes.id is not None:

            track_ids = boxes.id.int().cpu().tolist()

        else:

            track_ids = [None] * len(boxes)

        for box, class_id, confidence, track_id in zip(
            coordinates,
            classes,
            confidences,
            track_ids,
        ):

            x1, y1, x2, y2 = map(int, box)

            # Bottom-centre point of the bounding box.
            foot_point = (
                float((x1 + x2) / 2),
                float(y2),
            )

            # Only consider vehicles inside this camera's ROI.
            inside_roi = cv2.pointPolygonTest(
                roi,
                foot_point,
                False,
            ) >= 0

            if not inside_roi:
                continue

            vehicle_count += 1

            total_pcu += PCU[class_id]

            class_name = model.names[class_id]

            if track_id is not None:

                if track_id not in camera["first_seen"]:

                    camera["first_seen"][track_id] = video_time

                first_seen_time = camera["first_seen"][track_id]

                track_duration = max(
                    0.0,
                    video_time - first_seen_time,
                )

                longest_track_duration = max(
                    longest_track_duration,
                    track_duration,
                )

                label = (
                    f"{class_name} "
                    f"ID:{track_id} "
                    f"{confidence:.2f}"
                )

                box_color = (0, 255, 0)

            else:

                label = (
                    f"{class_name} "
                    f"UNTRACKED "
                    f"{confidence:.2f}"
                )

                box_color = (0, 0, 255)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                2,
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
            )

    # Draw the ROI.
    cv2.polylines(
        frame,
        [roi],
        isClosed=True,
        color=(0, 255, 255),
        thickness=2,
    )

    # Calculate processing FPS independently per camera.
    camera["processed_frames"] += 1

    elapsed = (
        time.perf_counter() - camera["fps_start"]
    )

    if elapsed >= 1.0:

        camera["processing_fps"] = (
            camera["processed_frames"] / elapsed
        )

        camera["processed_frames"] = 0

        camera["fps_start"] = time.perf_counter()

    # Display information.
    cv2.putText(
        frame,
        camera_id,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        (
            f"Vehicles: {vehicle_count}  "
            f"PCU: {total_pcu:.1f}"
        ),
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
    )

    cv2.putText(
        frame,
        (
            f"Longest track: "
            f"{longest_track_duration:.1f}s"
        ),
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        (
            f"Detection FPS: "
            f"{camera['processing_fps']:.2f}"
        ),
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    # Resize only the display image.
    height, width = frame.shape[:2]

    display_height = int(
        height * DISPLAY_WIDTH / width
    )

    display_frame = cv2.resize(
        frame,
        (DISPLAY_WIDTH, display_height),
        interpolation=cv2.INTER_LINEAR,
    )

    return display_frame


# ============================================================
# 8. CHECK WHETHER ALL CAMERAS HAVE FINISHED
# ============================================================

def all_cameras_finished(cameras):

    for camera in cameras.values():

        with camera["lock"]:

            reader_finished = camera["reader_finished"]

            latest_sequence = camera["latest_sequence"]

            last_processed = camera["last_processed_sequence"]

        if not reader_finished:
            return False

        if last_processed < latest_sequence:
            return False

    return True


# ============================================================
# 9. MAIN PROGRAM
# ============================================================

def main():

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    cameras = {}

    stop_event = threading.Event()

    try:

        print("=" * 55)
        print("MULTI-CAMERA YOLO11 TRAFFIC DETECTION")
        print("=" * 55)

        cameras = initialize_cameras()

        start_video_readers(
            cameras,
            stop_event,
        )

        print("\nDetection started.")
        print("Three camera windows will be displayed.")
        print("Press Q to quit.\n")

        while True:

            for camera_id, camera in cameras.items():

                frame, sequence = get_latest_frame(camera)

                if frame is not None:

                    display_frame = process_camera_frame(
                        camera,
                        frame,
                        sequence,
                    )

                    cv2.imshow(
                        camera_id,
                        display_frame,
                    )

            # Keep the OpenCV windows responsive.
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                print("\nQ pressed. Stopping...")
                break

            if all_cameras_finished(cameras):

                print("\nAll videos have finished.")
                break

            # Avoid unnecessary CPU usage when no new frames exist.
            time.sleep(0.001)

    except KeyboardInterrupt:

        print("\nKeyboard interrupt received.")

    finally:

        stop_event.set()

        # Wait for all reader threads to finish before releasing captures.
        for camera in cameras.values():

            thread = camera["reader_thread"]

            if thread is not None:
                thread.join(timeout=5.0)

        for camera in cameras.values():

            camera["capture"].release()

        cv2.destroyAllWindows()

        print("\nAll camera resources released.")
        print("Program stopped.")


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
