
import unittest

from src.online.trial_manager import TrialManager


class TestTrialManager(unittest.TestCase):

    def setUp(self):
        self.manager = TrialManager(
            sfreq=250,
            window_seconds=4.0
        )

    def event(self, sample, code):
        return {
            "sample_index": sample,
            "code": code,
            "label": str(code)
        }

    def test_basic_trial(self):
        """正常Trial应能建立分类窗口。"""

        self.manager.process_events([
            self.event(100, 768),
            self.event(200, 769),
        ])

        self.assertEqual(len(self.manager.trials), 1)

        trial = self.manager.trials[0]

        self.assertEqual(trial.label, "Left Hand")
        self.assertEqual(trial.cue_sample, 200)

        self.assertTrue(
            self.manager.is_window_valid(200, 1200)
        )

    def test_artifact_does_not_block_online_classification(self):
        """1023只记录伪迹，不直接使Trial失效。"""

        self.manager.process_events([
            self.event(100, 768),
            self.event(200, 769),
            self.event(500, 1023),
        ])

        trial = self.manager.trials[0]

        self.assertTrue(trial.artifact_flag)
        self.assertEqual(trial.artifact_sample, 500)

        self.assertTrue(trial.valid)

        self.assertTrue(
            self.manager.is_window_valid(200, 1200)
        )

    def test_next_trial_before_window_end_invalidates_previous(self):
        """下一个Trial提前开始，前一个分类窗口必须失效。"""

        self.manager.process_events([
            self.event(100, 768),
            self.event(200, 769),

            # 前一个窗口应在1200结束
            # 但新Trial在1100就开始
            self.event(1100, 768),
        ])

        old_trial = self.manager.trials[0]

        self.assertFalse(old_trial.valid)

        self.assertEqual(
            old_trial.invalid_reason,
            "next_trial_started_before_classification_window_end"
        )

        self.assertFalse(
            self.manager.is_window_valid(200, 1200)
        )

    def test_next_trial_after_window_end_keeps_previous_valid(self):
        """下一个Trial在窗口结束之后开始，前一个窗口仍有效。"""

        self.manager.process_events([
            self.event(100, 768),
            self.event(200, 769),

            # 前一个窗口在1200结束
            self.event(1200, 768),
        ])

        old_trial = self.manager.trials[0]

        self.assertTrue(old_trial.valid)

        self.assertTrue(
            self.manager.is_window_valid(200, 1200)
        )

    def test_run_start_before_window_end_invalidates_previous(self):
        """Run提前切换，也必须使前一个窗口失效。"""

        self.manager.process_events([
            self.event(100, 32766),
            self.event(200, 768),
            self.event(300, 770),

            # 分类窗口应在1300结束
            self.event(1000, 32766),
        ])

        trial = self.manager.trials[0]

        self.assertFalse(trial.valid)

        self.assertEqual(
            trial.invalid_reason,
            "run_started_before_classification_window_end"
        )

    def test_same_sample_artifact_belongs_to_previous_trial(self):
        """1023与新Trial同一采样点时，先处理1023。"""

        self.manager.process_events([
            self.event(100, 768),
            self.event(200, 769),

            self.event(500, 1023),
            self.event(500, 768),
        ])

        old_trial = self.manager.trials[0]

        self.assertTrue(old_trial.artifact_flag)
        self.assertEqual(old_trial.artifact_sample, 500)

    def test_orphan_cue(self):
        """没有Trial Start的Cue应记录为孤立事件。"""

        self.manager.process_events([
            self.event(100, 769)
        ])

        self.assertEqual(len(self.manager.trials), 0)
        self.assertEqual(len(self.manager.orphan_events), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
