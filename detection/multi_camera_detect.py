
import time
import threading
import cv2

from detection.camera_manager import (
    initialize_cameras,
    get_latest_frame,
    all_cameras_finished,
)

from detection.video_reader import start_video_readers
from detection.detector import detect_vehicles
from detection.roi_processor import process_detections
from detection.result_builder import build_frame_result
from detection.visualizer import visualize_frame


def main():

    cameras = {}
    stop_event = threading.Event()

    try:

        # ====================================================
        # 1. INITIALIZE CAMERAS
        # ====================================================

        print("\n" + "=" * 60)
        print("MULTI-CAMERA YOLO11 TRAFFIC DETECTION")
        print("=" * 60)

        cameras = initialize_cameras()

        if not cameras:
            print("No cameras were initialized.")
            return

        print(f"\nInitialized cameras: {len(cameras)}")

        # ====================================================
        # 2. START VIDEO READER THREADS
        # ====================================================

        start_video_readers(cameras, stop_event)

        print("\nStarting multi-camera processing...")
        print("Press Q to stop.\n")

        # ====================================================
        # 3. MAIN PROCESSING LOOP
        # ====================================================

        while not stop_event.is_set():

            processed_any_frame = False

            for camera_id, camera in cameras.items():

                frame, sequence = get_latest_frame(camera)

                if frame is None:
                    continue

                processed_any_frame = True

                # --------------------------------------------
                # Calculate video timestamp
                # --------------------------------------------

                video_time = (
                    (sequence - 1) / camera["source_fps"]
                )

                # --------------------------------------------
                # YOLO detection and ByteTrack tracking
                # --------------------------------------------

                result = detect_vehicles(camera, frame)

                # --------------------------------------------
                # ROI filtering and traffic statistics
                # --------------------------------------------

                detections, statistics = process_detections(
                    camera,
                    result,
                    video_time
                )

                # --------------------------------------------
                # Build structured frame result
                # --------------------------------------------

                frame_result = build_frame_result(
                    camera,
                    sequence,
                    video_time,
                    detections,
                    statistics
                )

                # Keep the latest structured result available
                # for future traffic analysis and signal control.
                camera["latest_result"] = frame_result

                # --------------------------------------------
                # Draw overlays and prepare display
                # --------------------------------------------

                display_frame = visualize_frame(
                    camera,
                    frame,
                    frame_result
                )

                # --------------------------------------------
                # Display independent camera window
                # --------------------------------------------

                cv2.imshow(camera_id, display_frame)

                # Print one sample result per camera
                if not camera.get("sample_result_printed", False):

                    print(
                        f"\nFirst frame result: {camera_id}"
                    )

                    print(
                        f"Frame ID: {frame_result['frame_id']}"
                    )

                    print(
                        f"Vehicle count: "
                        f"{frame_result['vehicle_count']}"
                    )

                    print(
                        f"Total PCU: "
                        f"{frame_result['total_pcu']}"
                    )

                    print(
                        f"Source model: "
                        f"{frame_result['source_model']}"
                    )

                    camera["sample_result_printed"] = True

            # -----------------------------------------------
            # Keyboard handling
            # -----------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nQ pressed. Stopping cameras...")
                break

            # -----------------------------------------------
            # Check whether every video has finished
            # -----------------------------------------------

            if all_cameras_finished(cameras):

                print("\nAll camera videos have finished.")
                break

            # Avoid unnecessary busy looping when no new
            # frames are available.
            if not processed_any_frame:
                time.sleep(0.001)

    except KeyboardInterrupt:

        print("\nKeyboard interruption received.")

    except Exception as error:

        print("\nERROR DURING MULTI-CAMERA PROCESSING:")
        print(error)

        raise

    finally:

        # ====================================================
        # 4. STOP VIDEO READERS
        # ====================================================

        print("\nStopping video readers...")

        stop_event.set()

        for camera in cameras.values():

            reader_thread = camera.get("reader_thread")

            if reader_thread is not None:
                reader_thread.join(timeout=3.0)

        # ====================================================
        # 5. RELEASE VIDEO CAPTURES
        # ====================================================

        for camera in cameras.values():

            capture = camera.get("capture")

            if capture is not None:
                capture.release()

            if camera.get("reader_error"):
                print(
                    f"Reader error in {camera['id']}: "
                    f"{camera['reader_error']}"
                )

        # ====================================================
        # 6. CLOSE WINDOWS
        # ====================================================

        cv2.destroyAllWindows()

        print("\nAll cameras released.")
        print("Multi-camera processing stopped.")


if __name__ == "__main__":
    main()
