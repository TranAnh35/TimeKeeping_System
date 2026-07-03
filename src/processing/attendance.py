# src/processing/attendance.py
"""
Attendance decision module.

Face hold timing is handled by FaceTracker/main.py. This module only owns
cooldown and the final check-in/check-out callback, so a recognized track is
logged exactly once after it has already passed the hold/quality checks.
"""
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Set


class AttendanceAction(Enum):
    """Attendance action emitted by AttendanceTracker."""
    NONE = "none"
    HOLDING = "holding"  # Kept for compatibility; no longer emitted here.
    CHECK_IN = "check_in"
    CHECK_OUT = "check_out"


@dataclass
class ProcessResult:
    """Result of processing a recognized face."""
    name: str
    action: AttendanceAction = AttendanceAction.NONE
    hold_progress: float = 1.0
    hold_remaining: float = 0.0
    should_log: bool = False

    @property
    def is_holding(self) -> bool:
        return self.action == AttendanceAction.HOLDING

    @property
    def is_complete(self) -> bool:
        return self.action in (AttendanceAction.CHECK_IN, AttendanceAction.CHECK_OUT)


class CooldownTracker:
    """Track cooldown between attendance events for each person."""

    def __init__(self, cooldown_seconds: float = 300):
        self.cooldown_seconds = cooldown_seconds
        self._last_event_time: Dict[str, float] = {}

    def is_in_cooldown(self, name: str, current_time: float) -> bool:
        if name not in self._last_event_time:
            return False
        return current_time - self._last_event_time[name] < self.cooldown_seconds

    def record_event(self, name: str, current_time: float):
        self._last_event_time[name] = current_time

    def record_checkin(self, name: str, current_time: float):
        """Backward-compatible alias for older call sites/tests."""
        self.record_event(name, current_time)

    def get_remaining_cooldown(self, name: str, current_time: float) -> float:
        if name not in self._last_event_time:
            return 0.0
        elapsed = current_time - self._last_event_time[name]
        return max(0.0, self.cooldown_seconds - elapsed)

    def get_cooldown_names(self) -> Set[str]:
        return set(self._last_event_time.keys())

    def reset(self):
        self._last_event_time.clear()


class AttendanceTracker:
    """
    Decide whether a recognized face should create an attendance event.

    hold_time is accepted for API compatibility, but the hold countdown now
    lives in FaceTracker/main.py to avoid double-counting the same face.
    """

    def __init__(self, hold_time: float = 1.5, cooldown_seconds: float = 300):
        self.hold_time = hold_time
        self.cooldown_tracker = CooldownTracker(cooldown_seconds)
        self._on_attendance_callback = None

    def set_attendance_callback(self, callback):
        """Set callback function(name: str) -> 'check_in' or 'check_out'."""
        self._on_attendance_callback = callback

    def process_face(self, name: str, current_time: Optional[float] = None) -> ProcessResult:
        """Log a recognized face unless it is still in cooldown."""
        if current_time is None:
            current_time = time.time()

        if self.cooldown_tracker.is_in_cooldown(name, current_time):
            return ProcessResult(name=name, action=AttendanceAction.NONE, should_log=False)

        action = AttendanceAction.CHECK_IN
        if self._on_attendance_callback:
            result = self._on_attendance_callback(name)
            if result == "check_out":
                action = AttendanceAction.CHECK_OUT

        self.cooldown_tracker.record_event(name, current_time)
        return ProcessResult(name=name, action=action, should_log=True)

    def cleanup_frame(self, recognized_names: Set[str]):
        """Compatibility hook; FaceTracker owns per-frame hold cleanup now."""
        return None

    def reset(self):
        self.cooldown_tracker.reset()


if __name__ == "__main__":
    print("=== Testing AttendanceTracker ===\n")

    tracker = AttendanceTracker(cooldown_seconds=5.0)
    call_count = {"count": 0}

    def mock_log(name):
        call_count["count"] += 1
        return "check_in" if call_count["count"] % 2 else "check_out"

    tracker.set_attendance_callback(mock_log)
    start_time = time.time()

    result = tracker.process_face("John", start_time)
    print(f"1. First event: {result.action.value}, should_log={result.should_log}")

    result = tracker.process_face("John", start_time + 1.0)
    print(f"2. Cooldown event: {result.action.value}, should_log={result.should_log}")

    result = tracker.process_face("John", start_time + 6.0)
    print(f"3. After cooldown: {result.action.value}, should_log={result.should_log}")

    print("\nTest complete!")

