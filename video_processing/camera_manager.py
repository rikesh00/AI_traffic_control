
from config_loader import ConfigLoader
from video_reader import VideoReader
from roi_manager import ROIManager
from lane_processor import LaneProcessor


class CameraManager:
    def __init__(self):
        self.cameras = {}

    def show_camera_info(self):
        for intersection_id, camera in self.cameras.items():
            video = camera["video"]

            print(f"\n{intersection_id}")
            print(f"FPS: {video.fps:.2f}")
            print(f"Resolution: {video.width}x{video.height}")
            print(f"Total frames: {video.total_frames}")

    def add_camera(self, config_path):
        config = ConfigLoader(config_path)

        intersection_id = config.get("intersection_id")

        if intersection_id in self.cameras:
            raise ValueError(
                f"Camera already registered: {intersection_id}"
            )

        video = VideoReader(config.get("video_path"))

        try:
            roi_manager = ROIManager(config.get("roi_path"))

            lane_processor = LaneProcessor(
                roi_manager=roi_manager,
                lane_id=config.get("lane_id")
            )

        except Exception:
            video.release()
            raise

        self.cameras[intersection_id] = {
            "video": video,
            "processor": lane_processor
        }

        print(f"Camera registered: {intersection_id}")

    def process_all(self):
        results = {}

        for intersection_id, camera in self.cameras.items():
            frame = camera["video"].read_frame()

            if frame is None:
                results[intersection_id] = None
                continue

            results[intersection_id] = (
                camera["processor"].process_frame(frame)
            )

        return results

    def release_all(self):
        for camera in self.cameras.values():
            camera["video"].release()

        self.cameras.clear()
