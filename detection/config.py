
from pathlib import Path
import json
import numpy as np


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "yolo11s.pt"

CONFIG_PATHS = [
    PROJECT_ROOT / "configs" / "intersection_1.json",
    PROJECT_ROOT / "configs" / "intersection_2.json",
    PROJECT_ROOT / "configs" / "intersection_3.json",
]


# ============================================================
# 2. VEHICLE CLASSES AND PCU WEIGHTS
# ============================================================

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


# ============================================================
# 3. YOLO SETTINGS
# ============================================================

IMAGE_SIZE = 640
CONFIDENCE = 0.10
IOU_THRESHOLD = 0.60
MAX_DETECTIONS = 100


# ============================================================
# 4. DISPLAY AND VIDEO SETTINGS
# ============================================================

DISPLAY_WIDTH = 960
DEFAULT_FPS = 30.0


# ============================================================
# 5. CAMERA CONFIGURATION LOADER
# ============================================================

def load_camera_config(config_path):

    config_path = Path(config_path)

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
