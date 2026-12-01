import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.training.headless import HeadlessGame


def text(groups):
    return '<think></think><|action_start|>0 0 0 ; '+' ; '.join(' '.join(g) for g in groups)+'<|action_end|>'


class CounterfactualOutcomeTests(unittest.TestCase):
    def case(self,game):
        return {'episode_id':game.episode_id,'frame_id':0,'task':game.variant,'clock':{'id':game.clock_id},
                'allowed_keys':list('WASD'),'mouse_allowed':False}

    def test_partial_action_can_reach_goal_without_exact_expert_bundle_or_live_execution(self):
        from scripts.training.gamer_outcomes import replay_suggestion
        game=HeadlessGame(variant='reach',seed=0);state=game.snapshot();original=copy.deepcopy(state)
        with patch.object(HeadlessGame,'step',side_effect=AssertionError('live step forbidden')):
            result=replay_suggestion(text([('W',)]*4+[()]*2),self.case(game),state)
        self.assertTrue(result['replayed']);self.assertTrue(result['goal']);self.assertFalse(result['no_motion'])
        self.assertEqual(state,original)
        self.assertEqual(result['execution'],'counterfactual-only')

    def test_invalid_control_is_rejected_without_repair_or_fallback_replay(self):
        from scripts.training.gamer_outcomes import replay_suggestion
        game=HeadlessGame(seed=0)
        with patch.object(HeadlessGame,'replay_snapshot',side_effect=AssertionError('invalid action was replayed')):
            result=replay_suggestion(text([('Up',)]*6),self.case(game),game.snapshot())
        self.assertFalse(result['replayed']);self.assertIsNone(result['reward'])

    def test_nonempty_opposing_keys_can_have_no_motion_and_hazard_is_reported(self):
        from scripts.training.gamer_outcomes import replay_suggestion
        game=HeadlessGame(variant='hazard',seed=0);case=self.case(game);state=game.snapshot()
        cancelled=replay_suggestion(text([('W','S')]*6),case,state)
        self.assertTrue(cancelled['no_motion']);self.assertFalse(cancelled['text_noop'])
        hazard=replay_suggestion(text([('S',)]*6),case,state)
        self.assertTrue(hazard['hazard']);self.assertFalse(hazard['goal'])
        with self.assertRaises(ValueError):replay_suggestion(text([('W',)]*6),dict(case,frame_id=1),state)

    def test_pipeline_rechecks_real_ledger_and_keeps_counterfactual_separate(self):
        from scripts.training.collect_headless import collect
        from scripts.training.gamer_cases import audited_rows,case_from_row
        from scripts.training.gamer_compare import assess
        from scripts.training.gamer_outcomes import evaluate
        from scripts.training.data import sha256_file
        class Clock:
            def __init__(self):self.value=0
            def ns(self):return self.value
            def sleep(self,seconds):self.value+=round(seconds*1e9)
        with tempfile.TemporaryDirectory() as temp,redirect_stdout(io.StringIO()):
            root=Path(temp);data=root/'source'
            collect(data,counts={'train':1,'validation':1,'test':1},clock_factory=Clock)
            rows,witness=audited_rows(data);case=case_from_row(rows[0],'controls',data)
            manifest={'cases':[case],'source_witnesses':{'controls':{k:v for k,v in witness.items() if k!='report'}}}
            path=root/'manifest.json';path.write_text(json.dumps(manifest))
            run=root/'run';run.mkdir()
            config={'manifest':manifest,'model':{'fingerprint':'synthetic-offline-fixture'}}
            (run/'config.json').write_text(json.dumps(config))
            completion=text([('W',)]*4+[()]*2)
            row={'case_id':case['case_id'],'condition':'raw','seed':1,'runtime_error':None,'full_text':completion,
                 **assess(completion,case)}
            (run/'results.jsonl').write_text(json.dumps(row)+'\n')
            audit={'manifest_sha256':sha256_file(path),'model_fingerprint':config['model']['fingerprint'],'requests':1,
                   'evidence':[{'config_sha256':sha256_file(run/'config.json'),'results_sha256':sha256_file(run/'results.jsonl')}]}
            audit_path=root/'audit.json';audit_path.write_text(json.dumps(audit))
            source_hash=sha256_file(data/'episodes.jsonl')
            with patch.object(HeadlessGame,'step',side_effect=AssertionError('live execution forbidden')):
                report=evaluate(path,audit_path,[run],root/'outcomes')
            self.assertEqual(report['groups']['raw']['goal'],1)
            self.assertEqual(report['groups']['raw']['exact_reference'],0)
            self.assertEqual(sha256_file(data/'episodes.jsonl'),source_hash)


if __name__=='__main__':unittest.main()
