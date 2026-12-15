
from config_loader import ConfigLoader

config = ConfigLoader("configs/intersection_1.json")

print("Configuration loaded successfully!")

print("Intersection:", config.get("intersection_id"))
print("Video:", config.get("video_path"))
print("ROI:", config.get("roi_path"))
print("Lane:", config.get("lane_id"))
