
import cv2
import time
import threading
import numpy as np

from ultralytics import YOLO

from detection.config import (
    MODEL_PATH,
    CONFIG_PATHS,
    DEFAULT_FPS,
    load_camera_config,
)


# ============================================================
# 1. INITIALIZE CAMERAS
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

            # Validate ROI against video dimensions.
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

            # One model per camera keeps ByteTrack states independent.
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

                # Tracking timeline
                "first_seen": {},

                "active": True,
            }

            print(f"{camera_id} initialized.")

    except Exception:

        # Release cameras that were successfully initialized.
        for camera in cameras.values():
            camera["capture"].release()

        raise

    return cameras


# ============================================================
# 2. GET LATEST AVAILABLE FRAME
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

        # Copy frame so processing cannot modify reader buffer.
        frame = camera["latest_frame"].copy()

        sequence = camera["latest_sequence"]

        camera["last_processed_sequence"] = sequence

    return frame, sequence


# ============================================================
# 3. CHECK WHETHER ALL CAMERAS HAVE FINISHED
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
