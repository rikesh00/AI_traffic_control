
import json
from pathlib import Path


class ConfigLoader:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.project_root = self.config_path.parent.parent
        self.config = self.load_config()

    def load_config(self):
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration not found: {self.config_path}"
            )

        with self.config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        required_fields = [
            "intersection_id",
            "video_path",
            "roi_path",
            "lane_id"
        ]

        for field in required_fields:
            if field not in config:
                raise ValueError(
                    f"Missing required configuration field: {field}"
                )

        config["video_path"] = str(
            (self.project_root / config["video_path"]).resolve()
        )

        config["roi_path"] = str(
            (self.project_root / config["roi_path"]).resolve()
        )

        return config

    def get(self, key):
        return self.config[key]
