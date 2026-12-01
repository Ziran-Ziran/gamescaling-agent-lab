import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace


class Image:
    size=(2,1)
    def __init__(self,value):self.value=value
    def convert(self,mode):return self
    def tobytes(self):return bytes([self.value])*6


class Environment:
    def __init__(self):self.game=self
    def reset(self,seed):self.seed=seed;self.tic=10;self.calls=0;self.done=False;return self.observe()
    def observe(self):return Image(self.calls)
    def get_episode_time(self):return self.tic
    def get_total_reward(self):return float(self.calls)
    def game_variables(self):return {'KILLCOUNT':float(self.calls),'HEALTH':100.0}
    def step(self,chunk):
        self.calls+=1;self.tic+=6;self.done=self.calls==2
        return {'reward':1.0,'total_reward':float(self.calls),'tics_elapsed':self.calls*6,'done':self.done}


class VizDoomProbeTests(unittest.TestCase):
    def test_trace_stops_at_terminal_and_keeps_raw_actions_and_actual_clock(self):
        from scripts.training.vizdoom_probe import trace_control
        actions=SimpleNamespace(parse_chunk=lambda raw:raw,chunk_to_vectors=lambda chunk,**kw:[[1]]*6)
        rows=list(trace_control(Environment(),actions,20261201,'fire',pause_seconds=0))
        self.assertEqual([r['kind'] for r in rows],['reset','step','step'])
        self.assertEqual(rows[1]['clock']['executed_tics'],6)
        self.assertIn('LB',rows[1]['raw_action'])
        self.assertTrue(rows[-1]['after']['done'])
        self.assertEqual(rows[-1]['after']['total_reward'],2)

    def test_corrupt_trace_is_rejected_by_independent_replay(self):
        from scripts.training.vizdoom_probe import trace_control
        from scripts.training.vizdoom_audit import replay_trace
        actions=SimpleNamespace(parse_chunk=lambda raw:raw,chunk_to_vectors=lambda chunk,**kw:[[1]]*6)
        rows=list(trace_control(Environment(),actions,20261201,'fire',pause_seconds=0))
        report=replay_trace(Environment(),actions,rows)
        self.assertEqual(report['steps_verified'],2)
        rows[1]['info']['reward']=99
        with self.assertRaisesRegex(ValueError,'transition'):replay_trace(Environment(),actions,rows)

    def test_partial_terminal_packet_keeps_planned_and_executed_prefix_separate(self):
        from scripts.training.vizdoom_probe import trace_control
        class Partial(Environment):
            def step(self,chunk):
                info=super().step(chunk)
                if self.done:self.tic-=4
                return info
        actions=SimpleNamespace(parse_chunk=lambda raw:raw,chunk_to_vectors=lambda chunk,**kw:[[1]]*6)
        row=list(trace_control(Partial(),actions,20261201,'fire',pause_seconds=0))[-1]
        self.assertEqual(len(row['planned_vectors']),6)
        self.assertEqual(len(row['executed_vectors']),2)

    def test_retagged_policy_or_incomplete_prefix_cannot_be_a_completed_control(self):
        from scripts.training.vizdoom_probe import trace_control
        from scripts.training.vizdoom_audit import replay_trace
        actions=SimpleNamespace(parse_chunk=lambda raw:raw,chunk_to_vectors=lambda chunk,**kw:[[1]]*6)
        rows=list(trace_control(Environment(),actions,20261201,'fire',pause_seconds=0))
        with self.assertRaisesRegex(ValueError,'incomplete'):replay_trace(Environment(),actions,rows[:-1])
        rows[0]['policy']='idle'
        with self.assertRaisesRegex(ValueError,'policy'):replay_trace(Environment(),actions,rows)

    def test_all_summary_fields_are_independently_recomputed(self):
        from scripts.training.vizdoom_probe import trace_control,summarize
        from scripts.training.vizdoom_audit import verified_summary
        actions=SimpleNamespace(parse_chunk=lambda raw:raw,chunk_to_vectors=lambda chunk,**kw:[[1]]*6)
        rows=list(trace_control(Environment(),actions,20261201,'fire',pause_seconds=0))
        expected=summarize(rows,2)
        verified_summary(expected,rows,2)
        for field in ['kills','dead','reward_sum','partial_chunks']:
            bad=dict(expected);bad[field]=999
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'summary'):
                verified_summary(bad,rows,2)

    def test_full_audit_rejects_resealed_summary_forgery(self):
        from scripts.training import vizdoom_audit as module
        from scripts.training.vizdoom_probe import trace_control,summarize
        from scripts.training.data import sha256_file
        actions=SimpleNamespace(parse_chunk=lambda raw:raw,chunk_to_vectors=lambda chunk,**kw:[[1]]*6)
        rows=list(trace_control(Environment(),actions,20261201,'fire',pause_seconds=0))
        engine=Environment();engine.close=lambda:None
        modules={'action':actions,'env':SimpleNamespace(VizDoomEnv=lambda spec:engine),
                 'games':SimpleNamespace(get_game=lambda name:name)}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/'run';run.mkdir()
            config={'upstream_root':temp,'upstream_files':{},'engine':{},'seed':20261201,'policy':'fire',
                    'game':'defend_the_line','max_steps':350,'execution':'cpu-engine-only',
                    'actor_source_sha256':{name:sha256_file(Path(module.__file__).parent/name)
                        for name in ['vizdoom_probe.py','vizdoom_contract.py','data.py']}}
            (run/'config.json').write_text(json.dumps(config))
            (run/'steps.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
            saved=summarize(rows,2);saved['kills']=999
            (run/'result.json').write_text(json.dumps(saved))
            marker={name:sha256_file(run/name) for name in ['config.json','steps.jsonl','result.json']}
            (run/'complete.json').write_text(json.dumps(marker))
            with patch.object(module,'verify_upstream',return_value={}),patch.object(module,'engine_identity',return_value={}),\
                 patch.object(module,'load_upstream',return_value=modules):
                engine.episode_score=lambda:2
                with self.assertRaisesRegex(ValueError,'summary'):module.audit(run,root/'audit.json')
                config['actor_source_sha256']={}
                (run/'config.json').write_text(json.dumps(config))
                marker['config.json']=sha256_file(run/'config.json')
                (run/'complete.json').write_text(json.dumps(marker))
                with self.assertRaisesRegex(ValueError,'actor source'):module.audit(run,root/'audit.json')


if __name__=='__main__':unittest.main()
