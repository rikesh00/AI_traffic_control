
import cv2
import time

from camera_manager import CameraManager


CONFIG_PATHS = [
    "configs/intersection_1.json",
    "configs/intersection_2.json",
    "configs/intersection_3.json"
]


def main():
    camera_manager = CameraManager()

    try:
        for config_path in CONFIG_PATHS:
            camera_manager.add_camera(config_path)

        camera_manager.show_camera_info()

        print("Press Q to quit.")

        frame_count = 0
        start_time = time.time()

        while True:
            results = camera_manager.process_all()

            if not results:
                print("No more frames available.")
                break

            for intersection_id, result in results.items():
                cv2.imshow(
                    intersection_id,
                    result["frame"]
                )

            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Playback stopped by user.")
                break

            elapsed = time.time() - start_time

            if elapsed >= 2:
                fps = frame_count / elapsed

                print(
                    f"Camera Manager Processing FPS: {fps:.2f}"
                )

                frame_count = 0
                start_time = time.time()

    finally:
        camera_manager.release_all()
        cv2.destroyAllWindows()
        print("Camera manager resources released.")


if __name__ == "__main__":
    main()
