
import cv2

from video_reader import VideoReader
from roi_manager import ROIManager


# Open the video
video = VideoReader("balkumari.mp4")

# Load the single-lane ROI
roi_manager = ROIManager("roi_balkumari_lane1.json")

print("ROI loaded successfully!")
print("ROI coordinates:")
print(roi_manager.roi)

# Read the first frame
frame = video.read_frame()

if frame is not None:
    # Draw the ROI boundary
    roi_manager.draw_roi(frame)

    cv2.imshow("Single Lane ROI Test", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

video.release()
print("ROI test completed.")
