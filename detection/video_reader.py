
import threading
import time


def video_reader(camera, stop_event):
    """
    Continuously reads frames from one camera in a separate thread.

    Only the latest frame is stored.
    Older unprocessed frames are automatically replaced.
    """

    capture = camera["capture"]
    source_fps = camera["source_fps"]

    frame_interval = 1.0 / source_fps
    next_frame_time = time.perf_counter()

    try:
        while not stop_event.is_set():

            success, frame = capture.read()

            if not success:
                break

            # Update the latest-frame buffer safely.
            with camera["lock"]:
                camera["latest_frame"] = frame
                camera["latest_sequence"] += 1

            # Pace reading at the video's original FPS.
            next_frame_time += frame_interval

            remaining = (
                next_frame_time - time.perf_counter()
            )

            if remaining > 0:
                stop_event.wait(remaining)

            else:
                # Reset schedule if decoding falls behind.
                next_frame_time = time.perf_counter()

    except Exception as error:
        camera["reader_error"] = str(error)

    finally:
        with camera["lock"]:
            camera["reader_finished"] = True

        print(f"\nReader finished: {camera['id']}")


def start_video_readers(cameras, stop_event):
    """
    Starts one independent reader thread per camera.
    """

    for camera in cameras.values():

        thread = threading.Thread(
            target=video_reader,
            args=(camera, stop_event),
            name=f"Reader-{camera['id']}",
            daemon=True,
        )

        camera["reader_thread"] = thread

        thread.start()

    print("\nAll video readers started.")
