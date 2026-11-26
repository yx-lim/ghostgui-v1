"""RobotStateTimeline.sample_state neighbour lookup (Qt-free)."""
import random
import unittest

import numpy as np

from core.models import MuJoCoRobotAdapter, RobotStateTimeline


class SampleStateNeighbourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = MuJoCoRobotAdapter("g1")

    def _reference(self, timeline, time):
        # The previous linear-scan implementation, kept as the oracle.
        key = timeline.time_key(time)
        if key in timeline.states:
            return timeline.states[key]
        times = sorted(timeline.states)
        lower = max((value for value in times if value < key), default=None)
        upper = min((value for value in times if value > key), default=None)
        if lower is not None and upper is not None:
            fraction = (key - lower) / (upper - lower)
            return timeline._interpolate(
                timeline.states[lower], timeline.states[upper], fraction
            )
        return timeline.states[lower if lower is not None else upper]

    def test_bisect_lookup_matches_linear_scan_inside_and_outside_range(self):
        generator = random.Random(7)
        timeline = RobotStateTimeline(self.adapter, initial_time=0.5)
        home = self.adapter.home_qpos
        # Insert out of order so dict order differs from time order.
        for time in generator.sample([round(0.05 * i, 6) for i in range(1, 60)], 25):
            qpos = home.copy()
            qpos[-1] += time
            timeline.set_state(time, qpos)
        probes = [0.0, 0.001, 3.5, 10.0] + [generator.uniform(0, 3.2) for _ in range(300)]
        probes += list(timeline.states)  # exact hits
        for time in probes:
            with self.subTest(time=time):
                np.testing.assert_allclose(
                    timeline.sample_state(time), self._reference(timeline, time)
                )

    def test_direct_state_reassignment_is_respected(self):
        # Services replace ``states`` wholesale; nothing may be cached.
        timeline = RobotStateTimeline(self.adapter)
        first = self.adapter.home_qpos.copy()
        second = first.copy()
        second[-1] += 0.2
        timeline.set_state(1.0, second)
        self.assertAlmostEqual(timeline.sample_state(0.5)[-1], first[-1] + 0.1)
        timeline.states = {0.0: second.copy(), 1.0: first.copy()}
        self.assertAlmostEqual(timeline.sample_state(0.5)[-1], first[-1] + 0.1)
        timeline.states.pop(1.0)
        self.assertAlmostEqual(timeline.sample_state(0.5)[-1], second[-1])


if __name__ == "__main__":
    unittest.main()
