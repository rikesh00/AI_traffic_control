
import json
import cv2
import numpy as np


class ROIManager:
    def __init__(self, roi_path):
        self.roi_path = roi_path
        self.roi = self.load_roi()

    def load_roi(self):
        with open(self.roi_path, "r") as file:
            points = json.load(file)

        if len(points) < 3:
            raise ValueError("ROI must contain at least 3 points.")

        roi = np.array(points)

        if roi.ndim != 2 or roi.shape[1] != 2:
            raise ValueError("ROI coordinates must be [x, y] pairs.")

        if not np.issubdtype(roi.dtype, np.number):
            raise ValueError("ROI coordinates must be numeric.")

        if not np.all(np.isfinite(roi)):
            raise ValueError("ROI coordinates must be finite numbers.")

        if not np.all(roi == np.floor(roi)):
            raise ValueError("ROI coordinates must be integers.")

        return roi.astype(np.int32)

    def validate_frame(self, frame):
        height, width = frame.shape[:2]

        if np.any(self.roi[:, 0] < 0) or np.any(self.roi[:, 0] >= width):
            raise ValueError(
                f"ROI X coordinates must be between 0 and {width - 1}."
            )

        if np.any(self.roi[:, 1] < 0) or np.any(self.roi[:, 1] >= height):
            raise ValueError(
                f"ROI Y coordinates must be between 0 and {height - 1}."
            )

        return True

    def contains_point(self, point):
        result = cv2.pointPolygonTest(
            self.roi,
            (float(point[0]), float(point[1])),
            False
        )

        return result >= 0

    def draw_roi(self, frame, color=(0, 255, 255), thickness=2):
        self.validate_frame(frame)

        cv2.polylines(
            frame,
            [self.roi],
            isClosed=True,
            color=color,
            thickness=thickness
        )

        return frame

    def apply_mask(self, frame):
        self.validate_frame(frame)

        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        cv2.fillPoly(mask, [self.roi], 255)

        masked_frame = cv2.bitwise_and(
            frame,
            frame,
            mask=mask
        )

        return masked_frame
