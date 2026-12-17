
from detection.config import (
    PCU,
    IMAGE_SIZE,
    CONFIDENCE,
    IOU_THRESHOLD,
    MAX_DETECTIONS,
)


def detect_vehicles(camera, frame):
    """
    Run YOLO detection and ByteTrack tracking
    for one camera frame.

    Each camera uses its own YOLO model instance,
    preserving independent tracking states.

    Returns:
        Ultralytics Results object
    """

    model = camera["model"]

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

    return result
