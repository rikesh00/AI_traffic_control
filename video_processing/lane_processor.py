
class LaneProcessor:
    def __init__(self, roi_manager, lane_id):
        self.roi_manager = roi_manager
        self.lane_id = lane_id

    def process_frame(self, frame):
        # Keep the original frame unchanged
        original_frame = frame.copy()

        # Create a masked frame containing only the lane
        masked_frame = self.roi_manager.apply_mask(frame)

        # Draw ROI boundary and lane label on original frame
        self.roi_manager.draw_roi(original_frame)

        import cv2

        cv2.putText(
            original_frame,
            f"Incoming Lane: {self.lane_id}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        return {
            "frame": original_frame,
            "masked_frame": masked_frame,
            "lane_id": self.lane_id,
            "roi": self.roi_manager.roi
        }
