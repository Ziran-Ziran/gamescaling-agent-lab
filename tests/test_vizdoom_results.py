import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.training.vizdoom_results import aggregate_scores,percentile


class VizDoomResultsTests(unittest.TestCase):
    def cases(self):
        seeds=list(range(100,120))
        rows={actor:[{'seed':s,'score':5.0,'attack_tics':0} for s in seeds]
              for actor in ['idle','fire','08','2b']}
        return seeds,rows

    def test_reliable_low_scores_do_not_become_capability_or_missing_zeros(self):
        seeds,rows=self.cases();report=aggregate_scores(seeds,rows)
        self.assertTrue(report['complete_paired_scores'])
        self.assertFalse(report['models']['08']['g1b_operational_gate'])
        rows['08'].pop()
        with self.assertRaisesRegex(ValueError,'coverage'):aggregate_scores(seeds,rows)

    def test_gate_pairs_by_seed_requires_strict_wins_and_positive_delta(self):
        seeds,rows=self.cases()
        for row in rows['08'][:11]:row.update(score=6,attack_tics=1)
        rows['08'].reverse()
        report=aggregate_scores(seeds,rows)
        self.assertTrue(report['models']['08']['g1b_operational_gate'])
        self.assertEqual(report['models']['08']['versus_idle']['wins'],11)
        self.assertEqual(report['models']['08']['versus_idle']['ties'],9)
        self.assertAlmostEqual(report['models']['08']['versus_idle']['mean_reward_delta'],.55)
        rows['08'][0]['score']=-100
        self.assertFalse(aggregate_scores(seeds,rows)['models']['08']['g1b_operational_gate'])

    def test_duplicate_nonfinite_and_boolean_results_are_rejected(self):
        seeds,original=self.cases()
        for field,value in [('seed',100),('score',float('nan')),('score',True),('attack_tics',-1)]:
            rows=copy.deepcopy(original);rows['2b'][1][field]=value
            with self.assertRaises(ValueError):aggregate_scores(seeds,rows)

    def test_latency_percentile_uses_linear_interpolation(self):
        self.assertEqual(percentile([4,1,3,2],.5),2.5)
        self.assertAlmostEqual(percentile([4,1,3,2],.95),3.85)
        with self.assertRaises(ValueError):percentile([], .5)

    def test_negative_or_inconsistent_warmup_metadata_is_rejected(self):
        from scripts.training.vizdoom_results import read_warmup
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw={'status':200,'elapsed_seconds':2,'text':'{"model":"test"}'}
            parsed={'status':200,'elapsed_seconds':2.1,'body':{'model':'test'}}
            (root/'warmup-wire.json').write_text(json.dumps(raw))
            (root/'warmup.json').write_text(json.dumps(parsed))
            self.assertEqual(read_warmup(root),2.1)
            for value in [-1,float('nan')]:
                parsed['elapsed_seconds']=value;(root/'warmup.json').write_text(json.dumps(parsed))
                with self.assertRaises(ValueError):read_warmup(root)
            parsed.update(elapsed_seconds=2.1,body={'model':'changed'})
            (root/'warmup.json').write_text(json.dumps(parsed))
            with self.assertRaises(ValueError):read_warmup(root)

    def test_file_reader_rejects_changed_artifacts_and_unbound_audits(self):
        from scripts.training.data import sha256_file
        from scripts.training.vizdoom_results import read_episode
        import scripts.training.vizdoom_policy_audit as auditor
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan={'fixture':'synthetic-no-engine'};digest='a'*64
            config={'actor':'idle','seed':100,'plan':plan,'plan_sha256':digest}
            result={'steps':1,'done':True,'score':0,'reward_sum':0,'reward_from_kills_and_death':0,'attack_tics':0}
            for name,value in [('config.json',config),('result.json',result)]:
                (root/name).write_text(json.dumps(value))
            (root/'steps.jsonl').write_text('{"kind":"reset"}\n{"kind":"step"}\n')
            (root/'wire.jsonl').write_text('')
            marker={n:sha256_file(root/n) for n in ['config.json','result.json','steps.jsonl','wire.jsonl']}
            (root/'complete.json').write_text(json.dumps(marker))
            audit={'plan_sha256':digest,'auditor_sha256':sha256_file(auditor.__file__),'torch_imported':False,
                   'steps_verified':1,'model_requests_verified':0,'done':True,
                   **{f'{field}_sha256':marker[field+'.json'+('l' if field=='steps' else '')] for field in ['config','steps','result']}}
            target=root/'audit.json';target.write_text(json.dumps(audit))
            self.assertEqual(read_episode(root,target,plan,digest,'idle',100)[0]['score'],0)
            audit['steps_sha256']='b'*64;target.write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError,'bound'):read_episode(root,target,plan,digest,'idle',100)
            (root/'wire.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError,'changed'):read_episode(root,target,plan,digest,'idle',100)
            (root/'complete.json').unlink()
            with self.assertRaises(OSError):read_episode(root,target,plan,digest,'idle',100)


if __name__=='__main__':unittest.main()
