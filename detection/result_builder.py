
def build_frame_result(camera, sequence, video_time, detections, statistics):
    """
    Build a standardized frame-level detection result.

    This result can later be passed directly to
    the traffic analysis and signal control modules.
    """

    return {
        "intersection_id": camera["id"],
        "lane_id": camera["lane_id"],

        "frame_id": int(sequence),
        "timestamp": round(float(video_time), 3),

        "source_model": "coco",

        "detections": detections,

        "vehicle_count": statistics["vehicle_count"],
        "total_pcu": statistics["total_pcu"],

        "longest_track_duration": statistics[
            "longest_track_duration"
        ],
    }
