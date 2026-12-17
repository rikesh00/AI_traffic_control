
import cv2

from detection.config import PCU


def process_detections(camera, result, video_time):
    """
    Process YOLO detections and determine ROI membership.

    Returns:
        detections: Structured list of detected vehicles.
        statistics: Vehicle count, PCU and tracking duration.
    """

    roi = camera["roi"]
    model = camera["model"]

    detections = []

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
            bottom_center = (
                float((x1 + x2) / 2),
                float(y2),
            )

            # Determine whether the vehicle is inside the ROI.
            inside_roi = cv2.pointPolygonTest(
                roi,
                bottom_center,
                False,
            ) >= 0

            class_name = model.names[class_id]

            pcu_value = PCU[class_id]

            track_duration = None

            # Calculate traffic statistics only for vehicles
            # inside the ROI.
            if inside_roi:

                vehicle_count += 1
                total_pcu += pcu_value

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

            # Keep all detections for downstream modules.
            detections.append({
                "class_id": int(class_id),
                "class_name": class_name,
                "confidence": float(confidence),
                "track_id": (
                    int(track_id)
                    if track_id is not None
                    else None
                ),
                "bbox": [x1, y1, x2, y2],
                "bottom_center": list(bottom_center),
                "inside_roi": bool(inside_roi),
                "pcu": float(pcu_value),
                "track_duration": track_duration,
                "is_emergency": False,
            })

    statistics = {
        "vehicle_count": vehicle_count,
        "total_pcu": round(total_pcu, 2),
        "longest_track_duration": round(
            longest_track_duration,
            2,
        ),
    }

    return detections, statistics
