"""Replay engine: push recorded trades into Worker queues exactly like the live feed would."""
import time
from dataclasses import dataclass


class Pacer:
    """Maps trade timestamps to wall-clock time. speed <= 0 means as fast as possible."""

    def __init__(self, speed: float, clock=time.perf_counter, sleep=time.sleep):
        self.speed, self.clock, self.sleep = speed, clock, sleep
        self._t0 = self._ts0 = None

    def wait(self, ts_ms: int):
        if self.speed <= 0:
            return
        if self._t0 is None:
            self._t0, self._ts0 = self.clock(), ts_ms
            return
        target = self._t0 + (ts_ms - self._ts0) / 1000.0 / self.speed
        delay = target - self.clock()
        if delay > 0.0005:
            self.sleep(delay)


@dataclass
class ReplayStats:
    pushed: int = 0
    dropped_unrouted: int = 0
    first_ts: int | None = None
    last_ts: int | None = None


def replay(stream, routes: dict, speed: float = 0.0, pacer: Pacer | None = None) -> ReplayStats:
    """`routes` maps SYMBOL -> object with put(), the same mapping the live feed uses."""
    pacer = pacer or Pacer(speed)
    st = ReplayStats()
    for item in stream:
        q = routes.get(item[0])
        if q is None:
            st.dropped_unrouted += 1
            continue
        pacer.wait(item[6])
        q.put(item)
        st.pushed += 1
        if st.first_ts is None:
            st.first_ts = item[6]
        st.last_ts = item[6]
    return st
