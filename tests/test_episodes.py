"""Synthetic side-view episodes on the monitor's two camera clocks."""
import unittest

from src.warning.episodes import episodes
from test_warning import OPTIONS, sample


class EpisodeTest(unittest.TestCase):
    def test_action_changes_keep_one_timer_and_first_actual_warning(self):
        rows = [sample(t, skew=skew) for t, skew in
                [(0, 7), (80, 5), (170, 9), (270, 9), (332, 10), (385, 3)]]
        for row in rows[2:4]:
            side = row["distraction"]
            side.update(class_id="c2", label="右手講電話",
                        probabilities=dict(side["probabilities"], c1=.02, c2=.82))
        rows.insert(2, sample(130, action=2, skew=None))  # Front only.
        rows.append(sample(440, action=0, skew=4))
        self.assertEqual(list(episodes(iter(rows), **OPTIONS)), [
            dict(start_ms=7, last_ms=388, duration_ms=381, warning_ms=342, samples=6,
                 actions=[dict(timestamp_ms=7, class_id="c1", label="右手傳訊息"),
                          dict(timestamp_ms=179, class_id="c2", label="右手講電話"),
                          dict(timestamp_ms=342, class_id="c1", label="右手傳訊息")],
                 end_reason="clear", next_sample_ms=444),
        ])

    def test_low_score_and_failed_side_read_end_distinct_short_episodes(self):
        low = sample(50, skew=8)
        side = low["distraction"]
        side.update(confidence=.6, probabilities=dict(side["probabilities"], c0=.24, c1=.6))
        failed = dict(sample(150, eyes=None, action=2, skew=None), unpaired_view="side")
        rows = [sample(0), low, sample(100, eyes=None, skew=None), failed, sample(200)]
        result = list(episodes(rows, **OPTIONS))
        self.assertEqual([(r["start_ms"], r["end_reason"], r["next_sample_ms"]) for r in result],
                         [(0, "low_confidence", 58), (100, "unreadable", 150), (200, "end_of_stream", None)])
        for row in result:
            self.assertEqual((row["samples"], row["duration_ms"], row["warning_ms"]), (1, 0, None))

    def test_gap_precedes_clear_and_restarts_at_next_positive(self):
        rows = [sample(0), sample(100), sample(150, action=2, skew=None),
                sample(201), sample(302, action=0)]
        result = list(episodes(rows, **OPTIONS))
        self.assertEqual([(r["start_ms"], r["last_ms"], r["end_reason"], r["next_sample_ms"]) for r in result],
                         [(0, 100, "gap", 201), (201, 201, "gap", 302)])

    def test_no_positive_has_no_episode_but_bad_timestamps_still_fail(self):
        rows = [sample(0, action=0), sample(50, action=2), sample(100, action=2, skew=None)]
        self.assertEqual(list(episodes(rows, **OPTIONS)), [])
        with self.assertRaises(ValueError):
            list(episodes(rows + [sample(100)], **OPTIONS))
