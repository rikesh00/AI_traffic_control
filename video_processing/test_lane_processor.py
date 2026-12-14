
import cv2

from video_reader import VideoReader
from roi_manager import ROIManager
from lane_processor import LaneProcessor
from config_loader import ConfigLoader


# Load intersection configuration
config = ConfigLoader("configs/intersection_1.json")

intersection_id = config.get("intersection_id")
video_path = config.get("video_path")
roi_path = config.get("roi_path")
lane_id = config.get("lane_id")

print(f"Starting video processing: {intersection_id}")

# Initialize processing components using configuration
video = VideoReader(video_path)
roi_manager = ROIManager(roi_path)

lane_processor = LaneProcessor(
    roi_manager=roi_manager,
    lane_id=lane_id
)

try:
    while True:
        frame = video.read_frame()

        if frame is None:
            break

        result = lane_processor.process_frame(frame)

        cv2.imshow(
            f"{intersection_id} - Processed Video",
            result["frame"]
        )

        cv2.imshow(
            f"{intersection_id} - Isolated Lane",
            result["masked_frame"]
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    video.release()
    cv2.destroyAllWindows()

print(f"Processing completed: {intersection_id}")
