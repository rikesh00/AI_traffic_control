
from config_loader import ConfigLoader
from video_reader import VideoReader
from roi_manager import ROIManager
from lane_processor import LaneProcessor


class CameraManager:
    def __init__(self):
        self.cameras = {}

    def add_camera(self, config_path):
        config = ConfigLoader(config_path)

        intersection_id = config.get("intersection_id")

        if intersection_id in self.cameras:
            raise ValueError(
                f"Camera already registered: {intersection_id}"
            )

        video = VideoReader(config.get("video_path"))
        roi_manager = ROIManager(config.get("roi_path"))

        lane_processor = LaneProcessor(
            roi_manager=roi_manager,
            lane_id=config.get("lane_id")
        )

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
