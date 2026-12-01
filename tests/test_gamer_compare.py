import unittest
from test_gamer_cases import sample
from pathlib import Path


class GamerCompareTests(unittest.TestCase):
    def api(self):
        from scripts.training import gamer_compare
        return gamer_compare

    def test_stop_ignores_quoted_action_end_in_unclosed_reasoning(self):
        m = self.api()
        self.assertFalse(m.action_complete('<think>format <|action_end|>'))
        self.assertFalse(m.action_complete('<think></think><|action_start|>0 0 0 ;'))
        self.assertTrue(m.action_complete('<think>format <|action_end|></think><|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>'))

    def test_semantic_failure_keeps_syntax_and_noop_separate(self):
        from scripts.training.gamer_cases import case_from_row
        m = self.api(); c = case_from_row(sample(), 'controls', Path('.'))
        result = m.assess('<think></think><|action_start|>0 0 0 ; Up ; ; ; ; ;<|action_end|>', c)
        self.assertTrue(result['strict_valid'])
        self.assertFalse(result['control_valid'])
        self.assertFalse(result['noop'])
        result = m.assess('<think></think><|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>', c)
        self.assertTrue(result['control_valid']); self.assertTrue(result['noop'])
        self.assertFalse(m.assess('<think>unfinished', c)['strict_valid'])

    def test_retained_panel_without_active_conditions_has_no_requests(self):
        manifest={'cases':[{'case_id':'unused','panel':'controls'},
                           {'case_id':'current','panel':'history'}],
                  'conditions':[{'id':'past','panel':'history','seeds':[3]}], 'seeds':[3,4]}
        self.assertEqual(list(self.api().planned_requests(manifest,'controls',3)),[])
        self.assertEqual(list(self.api().planned_requests(manifest,'history',4)),[])
        self.assertEqual(list(self.api().planned_requests(manifest,'history',3)),
                         [(manifest['cases'][1],manifest['conditions'][0],3)])


if __name__ == '__main__': unittest.main()
