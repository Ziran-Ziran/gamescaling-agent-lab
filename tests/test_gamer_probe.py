"""Gamer format checks use synthetic strings, never model or desktop input."""
import unittest


class GamerProbeTests(unittest.TestCase):
    def api(self):
        from scripts.training import gamer_probe
        return gamer_probe

    def test_reasoning_is_removed_only_after_closed_think(self):
        m = self.api()
        a = '<|action_start|>0 0 0 ; W ; W ; ; ; ;<|action_end|>'
        self.assertEqual(m.extract_action('<think>plan</think>\n' + a), a)
        self.assertEqual(m.extract_action('<think></think>' + a), a)
        self.assertEqual(m.extract_action('<think>3 > 2 and x < 5</think>' + a), a)
        self.assertEqual(m.extract_action('<think>The format is <|action_start|>X Y Z ; ...<|action_end|></think>' + a), a)
        for bad in ['<think>unclosed' + a, a + ' extra', a + a,
                    '<think></think>' + a.replace('0 0 0', '1001 0 0'),
                    '<think></think>' + a.replace(' W ', ' mystery ')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.extract_action(bad)

    def test_template_replaces_only_known_placeholders(self):
        m = self.api()
        template = 'header {GAME_NAME}\n{GAME_RULES}\n{KEY_BINDINGS}\n{GAME_NAME}'
        self.assertEqual(m.render_prompt(template, 'toy', 'rules', '- W -> up'),
                         'header toy\nrules\n- W -> up\ntoy')
        with self.assertRaises(ValueError):
            m.render_prompt('missing', 'toy', 'rules', '- W -> up')

    def test_prefill_does_not_force_reasoning_off(self):
        m = self.api()
        self.assertEqual(m.messages('rules')[-1]['content'], '<think>')
        self.assertEqual(m.messages('rules', reasoning=False)[-1]['content'], '<think>\n\n</think>')

    def test_multitoken_delimiter_roundtrip_is_valid(self):
        m = self.api()
        class Tokenizer:
            def encode(self, tag, **kwargs): return [1, 2, 3]
            def decode(self, ids, **kwargs): return '<|action_start|>'
        self.assertEqual(m.delimiter_ids(Tokenizer(), '<|action_start|>'), [1, 2, 3])
        with self.assertRaises(ValueError):
            m.delimiter_ids(Tokenizer(), '<|action_end|>')

    def test_valid_syntax_still_rejects_unbound_keys_and_forbidden_mouse(self):
        m = self.api()
        action = '<|action_start|>0 0 0 ; W ; W ; ; ; ;<|action_end|>'
        m.validate_controls(action, ['W', 'A', 'S', 'D'], False)
        for bad in (action.replace('; W', '; Up'), action.replace('0 0 0', '134 -24 0')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.validate_controls(bad, ['W', 'A', 'S', 'D'], False)

    def test_history_commits_only_valid_actual_action_and_preserves_pending_on_rejection(self):
        import base64
        import io
        from collections import deque
        from types import SimpleNamespace
        from PIL import Image
        from controller.policy_worker import Worker
        from scripts.training.data import strict_action
        proposed = '<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>'
        actual = '<|action_start|>0 0 0 ; S ; ; ; ; ;<|action_end|>'
        def parse(value):
            strict_action(value)
            return SimpleNamespace(parsed=True, truncated=False, mouse=(0, 0, 0),
                                   steps=[[]]*6, to_text=lambda: value)
        class Policy:
            cfg = SimpleNamespace(history_len=2)
            def __init__(self): self._history = deque()
            def act(self, image):
                self._history.append('unexecuted proposal')
                return SimpleNamespace(action=parse(proposed), text=proposed, latency_ms=1, error=None)
            def reset(self): self._history.clear()
        buf = io.BytesIO()
        Image.new('RGB', (2, 2)).save(buf, format='PNG')
        policy = Policy()
        worker = Worker(policy, lambda *args: args, lambda *args: 'encoded', parse)
        decision = worker.handle({'command': 'act', 'history_len': 2,
                                  'image_b64': base64.b64encode(buf.getvalue()).decode()})
        self.assertEqual(list(policy._history), [])
        with self.assertRaises(ValueError):
            worker.handle({'command': 'commit', 'pending_id': decision['pending_id'],
                           'actual_action': '<|action_start|>0 0 0 ; S<|action_end|>'})
        self.assertIsNotNone(worker.pending)
        self.assertEqual(list(policy._history), [])
        worker.handle({'command': 'commit', 'pending_id': decision['pending_id'], 'actual_action': actual})
        self.assertEqual(list(policy._history), [('encoded', '', actual)])
        worker.handle({'command': 'reset'})
        self.assertEqual(list(policy._history), [])


if __name__ == '__main__':
    unittest.main()
