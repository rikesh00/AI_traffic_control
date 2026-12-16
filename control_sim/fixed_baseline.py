from config import NUM_LANES, FIXED_GREEN_TIME, YELLOW_TIME, ALL_RED_TIME
from contracts import SignalDecision


class FixedBaselineController:
    def __init__(self):
        self.active_lane = 0
        self.phase = "GREEN"
        self.time_in_phase = 0.0

    def _phase_length(self):
        if self.phase == "GREEN":
            return FIXED_GREEN_TIME
        if self.phase == "YELLOW":
            return YELLOW_TIME
        return ALL_RED_TIME

    def _next_phase(self):
        if self.phase == "GREEN":
            self.phase = "YELLOW"
        elif self.phase == "YELLOW":
            self.phase = "ALL_RED"
        else:
            self.phase = "GREEN"
            self.active_lane = (self.active_lane + 1) % NUM_LANES

    def update(self, dt, snapshot=None) -> SignalDecision:
        self.time_in_phase += dt
        if self.time_in_phase >= self._phase_length():
            self.time_in_phase = 0.0
            self._next_phase()
        return {
            "active_lane": self.active_lane,
            "phase": self.phase,
            "green_duration": FIXED_GREEN_TIME,
            "reason": "fixed",
        }