"""Shared two-jaw actuation histories. A ball is always independently dynamic."""
from dataclasses import dataclass

from benchmark_v4.data.pilot import smooth


@dataclass(frozen=True)
class ReleasePlan:
    opening_s: float
    opening_duration_s: float
    lower_s: float | None = None
    lower_duration_s: float = .40

    def commands(self, time_s, *, clamp_peak_N=.48):
        closing = smooth(time_s, .14, .26)[0]
        opening = smooth(time_s, self.opening_s, self.opening_duration_s)[0]
        lift = smooth(time_s, .63, .50)[0]
        lower = 0. if self.lower_s is None else smooth(time_s, self.lower_s, self.lower_duration_s)[0]
        return clamp_peak_N*(closing-opening), .018*(lift-lower)

    @property
    def open_complete_s(self):
        return self.opening_s + self.opening_duration_s


RELEASES = {
    'air_release': ReleasePlan(2.03, .26),
    'place_release': ReleasePlan(2.40, .20, lower_s=1.95),
}
