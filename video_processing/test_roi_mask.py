
import cv2

from video_reader import VideoReader
from roi_manager import ROIManager


# Open video
video = VideoReader("balkumari.mp4")

# Load single-lane ROI
roi_manager = ROIManager("roi_balkumari_lane1.json")

print("ROI loaded successfully!")

try:
    while True:
        frame = video.read_frame()

        if frame is None:
            break

        # Create masked frame
        masked_frame = roi_manager.apply_mask(frame)

        # Create a copy with ROI boundary
        original_with_roi = frame.copy()
        roi_manager.draw_roi(original_with_roi)

        # Display both frames
        cv2.imshow("Original Video with ROI", original_with_roi)
        cv2.imshow("Masked Lane Region", masked_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    video.release()
    cv2.destroyAllWindows()

print("ROI masking test completed.")
