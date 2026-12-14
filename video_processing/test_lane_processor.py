
import cv2

from video_reader import VideoReader
from roi_manager import ROIManager
from lane_processor import LaneProcessor


video = VideoReader("balkumari.mp4")

roi_manager = ROIManager("roi_balkumari_lane1.json")

lane_processor = LaneProcessor(
    roi_manager=roi_manager,
    lane_id="LANE_1"
)

print("Integrated video processing started.")

try:
    while True:
        frame = video.read_frame()

        if frame is None:
            break

        result = lane_processor.process_frame(frame)

        original = result["frame"]
        masked = result["masked_frame"]

        cv2.imshow("Processed Video", original)
        cv2.imshow("Isolated Lane", masked)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    video.release()
    cv2.destroyAllWindows()

print("Processing completed.")
