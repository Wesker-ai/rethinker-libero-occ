"""When a manipulation phase needs fresh evidence or a different executor."""

from collections import deque


class ReviewWindow:
    """Separate physical progress, blocked motion, and a missing grasp or release."""

    def __init__(self, *, release_wait=8):
        self.samples = deque(maxlen=5)
        self.last_request = -100
        self.pending_release = None
        self.release_wait = release_wait

    def observe(self, point):
        if self.samples and point["step"] <= self.samples[-1]["step"]:
            raise ValueError("review samples must advance monotonically")
        previous = self.samples[-1] if self.samples else None
        self.samples.append(point)
        if previous and previous["held"] and not point["held"]:
            self.pending_release = (point["step"], previous["held"])
        if self.pending_release and (
            self.pending_release[1] in point["completed"]
            or self.pending_release[1] == point["held"]
        ):
            self.pending_release = None
        if point["step"] - self.last_request < 28:
            return None
        last = list(self.samples)[-3:]
        same = len(last) == 3 and all(p["phase"] == point["phase"] for p in last)
        blocked = sum(p["foreign_contact"] for p in last) >= 2
        changed = sum(p["receiver_changed"] for p in last) >= 2
        down_stall = sum(p["downward_error"] for p in last) >= 2
        if blocked and (point["held"] or self.pending_release):
            return "foreign_contact"
        if point["held"] and point["phase"] == "place" and changed and down_stall:
            return "receiver_change_and_stall"
        if self.pending_release and point["step"] - self.pending_release[0] >= self.release_wait:
            return "release_without_deposit"
        if (
            same
            and point["phase"] == "grasp"
            and all(p["grip_closed"] and not p["held"] for p in last)
        ):
            return "grasp_without_lift"
        if same and point["phase"] == "transport" and all(p["held"] == point["held"] for p in last):
            distance_span = max(p["receiver_distance"] for p in last) - min(
                p["receiver_distance"] for p in last
            )
            height_span = max(p["target_xyz"][2] for p in last) - min(
                p["target_xyz"][2] for p in last
            )
            if distance_span < 0.009 and height_span < 0.012:
                return "transport_without_progress"
        return None

    def requested(self, point):
        self.last_request = point["step"]
        self.pending_release = None
