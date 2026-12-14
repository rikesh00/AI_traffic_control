
import cv2
import time

from video_reader import VideoReader

video = VideoReader("balkumari.mp4")

fps = video.fps if video.fps > 0 else 30

print(f"Original video FPS: {fps:.2f}")
print("Press Q to quit.")

start_time = time.perf_counter()
frame_number = 0

try:
    while True:
        frame = video.read_frame()

        if frame is None:
            break

        cv2.imshow("Video Reader Test", frame)

        # Calculate when this frame should be displayed.
        target_time = start_time + (frame_number / fps)

        # Wait only for the remaining time.
        while True:
            remaining = target_time - time.perf_counter()

            if remaining <= 0:
                break

            wait_ms = max(1, int(remaining * 1000))

            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                raise KeyboardInterrupt

        frame_number += 1

except KeyboardInterrupt:
    print("Playback stopped by user.")

finally:
    video.release()
    cv2.destroyAllWindows()

print("Video playback finished.")
