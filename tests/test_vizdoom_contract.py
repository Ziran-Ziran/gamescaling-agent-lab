import hashlib
from pathlib import Path
import tempfile
import unittest


class VizDoomContractTests(unittest.TestCase):
    def test_sources_bind_exact_bytes_and_reject_corruption_or_escape(self):
        from scripts.training.vizdoom_contract import verify_files
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw=b'original source\n';(root/'source.py').write_bytes(raw)
            digest=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
            report=verify_files(root,{'source.py':digest})
            self.assertEqual(report['source.py']['git_blob'],digest)
            (root/'source.py').write_bytes(raw+b'!')
            with self.assertRaisesRegex(ValueError,'identity'):verify_files(root,{'source.py':digest})
            with self.assertRaisesRegex(ValueError,'relative'):verify_files(root,{'../escape.py':digest})

    def test_actual_six_tic_clock_is_separate_from_nominal_200ms(self):
        from scripts.training.vizdoom_contract import clock_transition
        actual=clock_transition(10,16,False)
        self.assertEqual(actual['nominal_chunk_ms'],200)
        self.assertEqual(actual['executed_tics'],6)
        self.assertAlmostEqual(actual['engine_ms'],6000/35)
        self.assertEqual(clock_transition(10,12,True)['executed_tics'],2)
        for before,after,done in [(10,12,False),(10,17,True),(10,10,False),(True,7,False)]:
            with self.subTest(before=before,after=after,done=done),self.assertRaises(ValueError):
                clock_transition(before,after,done)

    def test_only_declared_engineering_controls_and_seeds_are_supported(self):
        from scripts.training.vizdoom_contract import control_action,engineering_seed
        for policy in ['idle','fire','spin_fire']:
            self.assertEqual(control_action(policy).count(';'),6)
        self.assertIn('LB',control_action('fire'))
        self.assertNotIn('LB',control_action('idle'))
        with self.assertRaises(ValueError):control_action('oracle-from-target')
        self.assertEqual(engineering_seed(20261201),20261201)
        with self.assertRaises(ValueError):engineering_seed(12345)


if __name__=='__main__':unittest.main()
