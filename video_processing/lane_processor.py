
import cv2


class LaneProcessor:
    def __init__(self, roi_manager, lane_id):
        self.roi_manager = roi_manager
        self.lane_id = lane_id

    def process_frame(self, frame):
        processed_frame = frame.copy()

        self.roi_manager.draw_roi(processed_frame)

        cv2.putText(
            processed_frame,
            f"Incoming Lane: {self.lane_id}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        return {
            "frame": processed_frame,
            "lane_id": self.lane_id,
            "roi": self.roi_manager.roi
        }
