"""Causal saved-frame inputs; no torch or actual gameplay dependency."""
import copy
from pathlib import Path
import unittest

ACTION = '<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>'


def sample():
    return {'sample_id': 'ep:2', 'episode_id': 'ep', 'game_id': 'toy', 'task': 'reach',
            'frame_id': 2, 'captured_ns': 900_000_000,
            'rgb': {'path': 'current.png', 'sha256': 'a'*64},
            'source': {'id': 'own', 'kind': 'recorded', 'license': 'own'},
            'clock': {'id': 'clock', 'kind': 'monotonic', 'unit': 'ns'},
            'action': ACTION, 'reward': 100, 'feedback': {'goal': 'secret'},
            'history': [{'rgb': {'path': 'past.png', 'sha256': 'b'*64}, 'action': ACTION,
                         'frame_id': 1, 'captured_ns': 500_000_000, 'action_end_ns': 700_000_000}]}


class GamerCaseTests(unittest.TestCase):
    def api(self):
        from scripts.training import gamer_cases
        return gamer_cases

    def test_input_has_only_observations_rules_and_actual_past(self):
        m = self.api()
        c = m.case_from_row(sample(), 'controls', Path('.'))
        self.assertNotIn('action', c)
        self.assertNotIn('reward', c)
        self.assertNotIn('feedback', c)
        self.assertEqual(c['history'][0]['action'], ACTION)
        m.validate_case(c)
        for key in ['action', 'reward', 'future_action']:
            bad = copy.deepcopy(c); bad[key] = ACTION
            with self.subTest(key=key), self.assertRaises(ValueError): m.validate_case(bad)

    def test_history_rejects_future_or_current_frame_and_overlap(self):
        m = self.api(); c = m.case_from_row(sample(), 'history', Path('.'))
        for field, value in [('frame_id', 2), ('action_end_ns', 900_000_001),
                             ('captured_ns', 900_000_001)]:
            bad = copy.deepcopy(c); bad['history'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): m.validate_case(bad)
        bad = copy.deepcopy(c); bad['history'][0]['future_action'] = ACTION
        with self.assertRaises(ValueError): m.validate_case(bad)

    def test_messages_select_last_actual_history_and_keep_current_last(self):
        m = self.api(); c = m.case_from_row(sample(), 'history', Path('.'))
        msg, paths = m.build_messages(c, 'system rules', history_len=1, reasoning=True)
        self.assertEqual([x['role'] for x in msg], ['system', 'user', 'assistant', 'user', 'assistant'])
        self.assertEqual(msg[2]['content'], ACTION)
        self.assertEqual(msg[-1]['content'], '<think>')
        self.assertEqual(paths[-1], c['rgb']['path'])
        msg, paths = m.build_messages(c, 'system rules', history_len=0, reasoning=False)
        self.assertEqual(len(paths), 1)
        self.assertEqual(msg[-1]['content'], '<think>\n\n</think>')


if __name__ == '__main__': unittest.main()
