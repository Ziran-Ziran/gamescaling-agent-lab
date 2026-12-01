import unittest


class HistorySelectionTests(unittest.TestCase):
    def test_selects_last_eligible_frame_without_reordering_episodes(self):
        from scripts.training.gamer_history_cohort import select_history
        rows = [dict(episode_id='a', frame_id=0, history=[]),
                dict(episode_id='a', frame_id=1, history=[1]),
                dict(episode_id='a', frame_id=2, history=[1,2]),
                dict(episode_id='a', frame_id=4, history=[1,2,3,4]),
                dict(episode_id='b', frame_id=1, history=[1])]
        self.assertEqual([r['frame_id'] for r in select_history(rows,2)], [2,1])
        with self.assertRaises(ValueError): select_history(rows,3)


if __name__ == '__main__': unittest.main()
