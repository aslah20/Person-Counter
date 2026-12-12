import unittest

from app.counting import BidirectionalCounter


class CountingTests(unittest.TestCase):
    def setUp(self):
        # Vertical boundary; positive side is x < 50. Entry is positive → negative.
        self.counter = BidirectionalCounter((50, 0), (50, 100), entry_from=1,
                                            hysteresis=0.01, confirm_frames=2)

    def feed(self, *points, track_id=7):
        events = []
        for point in points:
            events += self.counter.update([(track_id, point)])
        return events

    def test_completed_crossing_counts_once_after_confirmation(self):
        events = self.feed((40, 50), (49, 50), (52, 50), (54, 50))
        self.assertEqual([e["direction"] for e in events], ["in"])
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 0))

    def test_turn_back_does_not_count(self):
        self.feed((40, 50), (49, 50), (52, 50), (49, 50), (40, 50))
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

    def test_same_person_can_enter_and_exit(self):
        self.feed((40, 50), (54, 50), (56, 50))
        events = self.feed((49, 50), (46, 50), (44, 50))
        self.assertEqual([e["direction"] for e in events], ["out"])
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 1))

    def test_crossing_outside_finite_line_is_ignored(self):
        counter = BidirectionalCounter((50, 20), (50, 80), entry_from=1,
                                       hysteresis=0.01, confirm_frames=2)
        for x in (40, 49, 52, 54, 56):
            counter.update([(1, (x, 10))])
        self.assertEqual((counter.in_count, counter.out_count), (0, 0))


if __name__ == "__main__":
    unittest.main()
