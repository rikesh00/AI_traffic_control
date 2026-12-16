from typing import TypedDict


class LaneStats(TypedDict):
    lane_id: int
    vehicle_count: int
    queue_length: int
    avg_wait_time: float
    arrival_rate: float
    priority_score: float
    emergency_detected: bool


class IntersectionSnapshot(TypedDict):
    timestamp: float
    lanes: list[LaneStats]


class SignalDecision(TypedDict):
    active_lane: int
    phase: str
    green_duration: float
    reason: str