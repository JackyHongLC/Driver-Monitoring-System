"""Check warning evidence against synthetic, half-open human annotations."""
import unittest

from src.warning.review import review


def interval(start, end, state="normal"):
    return dict(start_ms=start, end_ms=end, state=state)


class EpisodeReviewTest(unittest.TestCase):
    def test_adjacent_labels_cover_through_first_warning_and_skip_short_episodes(self):
        episodes = [dict(start_ms=10, warning_ms=30, last_ms=50),
                    dict(start_ms=60, warning_ms=None, last_ms=65),
                    dict(start_ms=70, warning_ms=90, last_ms=110)]
        intervals = [interval(10, 20), interval(20, 31), interval(31, 91, "distracted")]
        self.assertEqual(review(episodes, intervals), dict(false_alarm=1, supported=1, unverified=0))
        self.assertEqual(episodes[0]["verdict"], "false_alarm")
        self.assertNotIn("verdict", episodes[1])
        self.assertEqual(episodes[2]["verdict"], "supported")

    def test_both_endpoints_and_every_millisecond_between_need_one_state(self):
        for intervals in ([], [interval(11, 31)], [interval(10, 30)],
                          [interval(10, 20), interval(21, 31)],
                          [interval(10, 20), interval(20, 21, "distracted"), interval(21, 31)],
                          [interval(10, 30), interval(30, 31, "distracted")]):
            with self.subTest(intervals=intervals):
                episode = dict(start_ms=10, warning_ms=30, last_ms=40)
                self.assertEqual(review([episode], intervals), dict(false_alarm=0, supported=0, unverified=1))
                self.assertEqual(episode["verdict"], "unverified")

    def test_invalid_annotations_rejected_even_without_warnings(self):
        for intervals in (None, {}, [None], [dict(start_ms=0, end_ms=1)],
                          [interval(10, 20), interval(0, 10)], [interval(0, 11), interval(10, 20)],
                          [interval(-1, 1)], [interval(1, 1)], [interval(2, 1)], [interval(0, 1.5)],
                          [interval(False, 10)], [interval(0, True)], [interval(0, 10, "unknown")]):
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                review([], intervals)
