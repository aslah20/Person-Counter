"""Stateful line-crossing counter with a short confirmation window."""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

Point = Tuple[float, float]


@dataclass
class TrackState:
    side: Optional[int] = None
    candidate_side: Optional[int] = None
    candidate_frames: int = 0
    candidate_start: Optional[Point] = None
    previous: Optional[Point] = None
    side_anchor: Optional[Point] = None
    missed: int = 0


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersects(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Whether segment a-b crosses the finite counting segment c-d."""
    eps = 1e-7
    o1, o2 = _cross(a, b, c), _cross(a, b, d)
    o3, o4 = _cross(c, d, a), _cross(c, d, b)

    def on_segment(p: Point, q: Point, r: Point) -> bool:
        return (min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
                and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps)

    if ((o1 > eps and o2 < -eps or o1 < -eps and o2 > eps)
            and (o3 > eps and o4 < -eps or o3 < -eps and o4 > eps)):
        return True
    return ((abs(o1) <= eps and on_segment(a, c, b))
            or (abs(o2) <= eps and on_segment(a, d, b))
            or (abs(o3) <= eps and on_segment(c, a, d))
            or (abs(o4) <= eps and on_segment(c, b, d)))


class BidirectionalCounter:
    """Count completed, stable crossings of a finite line segment.

    A side change is accepted only after `confirm_frames` consecutive frames
    beyond the dead band. This filters jitter at the line and short detector
    glitches. Track IDs are expected to come from the selected tracker.
    """

    def __init__(self, line_a: Point, line_b: Point, *, entry_from: int = -1,
                 hysteresis: float = 0.012, confirm_frames: int = 2,
                 max_missed: int = 45):
        if line_a == line_b:
            raise ValueError("Counting line endpoints must be different")
        if entry_from not in (-1, 1):
            raise ValueError("entry_from must be -1 or 1")
        self.a, self.b = line_a, line_b
        self.entry_from = entry_from
        line_length = ((line_b[0] - line_a[0]) ** 2 + (line_b[1] - line_a[1]) ** 2) ** 0.5
        self.hysteresis = hysteresis * line_length
        self.confirm_frames = confirm_frames
        self.max_missed = max_missed
        self.tracks: Dict[int, TrackState] = {}
        self.in_count = 0
        self.out_count = 0

    def _signed_distance(self, point: Point) -> float:
        length = ((self.b[0] - self.a[0]) ** 2 + (self.b[1] - self.a[1]) ** 2) ** 0.5
        return _cross(self.a, self.b, point) / length

    def update(self, observations: Iterable[Tuple[int, Point]]) -> List[dict]:
        """Update with `(track_id, footpoint)` observations; return new events."""
        seen = set()
        events = []
        for raw_id, point in observations:
            track_id = int(raw_id)
            point = (float(point[0]), float(point[1]))
            seen.add(track_id)
            state = self.tracks.setdefault(track_id, TrackState())
            state.missed = 0
            distance = self._signed_distance(point)
            observed_side = 1 if distance > self.hysteresis else -1 if distance < -self.hysteresis else 0

            if observed_side and state.side is None:
                state.side = observed_side
                state.side_anchor = point
            elif observed_side and state.side is not None and observed_side != state.side:
                if state.candidate_side == observed_side:
                    state.candidate_frames += 1
                else:
                    state.candidate_side = observed_side
                    state.candidate_frames = 1
                    state.candidate_start = state.side_anchor
                if state.candidate_frames >= self.confirm_frames:
                    if state.candidate_start and _intersects(state.candidate_start, point, self.a, self.b):
                        direction = "in" if state.side == self.entry_from else "out"
                        if direction == "in":
                            self.in_count += 1
                        else:
                            self.out_count += 1
                        events.append({"track_id": track_id, "direction": direction})
                    state.side = observed_side
                    state.side_anchor = point
                    state.candidate_side = None
                    state.candidate_frames = 0
                    state.candidate_start = None
            elif observed_side and observed_side == state.side:
                state.candidate_side = None
                state.candidate_frames = 0
                state.candidate_start = None
                state.side_anchor = point
            state.previous = point

        for track_id in list(self.tracks):
            if track_id not in seen:
                self.tracks[track_id].missed += 1
                if self.tracks[track_id].missed > self.max_missed:
                    del self.tracks[track_id]
        return events
