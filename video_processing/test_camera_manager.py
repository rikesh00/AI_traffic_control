
import cv2

from camera_manager import CameraManager


manager = CameraManager()

try:
    # Register both independent intersections
    manager.add_camera("configs/intersection_1.json")
    manager.add_camera("configs/intersection_2.json")

    print("Both cameras registered successfully.")
    print("Press Q to quit.")

    while True:
        results = manager.process_all()

        if all(result is None for result in results.values()):
            break

        for intersection_id, result in results.items():
            if result is None:
                continue

            cv2.imshow(
                f"{intersection_id} - Processed",
                result["frame"]
            )

            cv2.imshow(
                f"{intersection_id} - Isolated Lane",
                result["masked_frame"]
            )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    manager.release_all()
    cv2.destroyAllWindows()

print("Both camera feeds processing completed.")
