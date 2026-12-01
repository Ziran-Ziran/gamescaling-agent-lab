import copy
import json
import unittest


class VizDoomPolicyTests(unittest.TestCase):
    def plan(self):
        from scripts.training.vizdoom_policy import PROTOCOL
        return {'phase':'engineering','game':'defend_the_line','seeds':[20261201,20261202],
                'max_steps':12,'protocol':copy.deepcopy(PROTOCOL),
                'models':{key:{'fingerprint':'a'*64,'served_name':'test-'+key} for key in ['08','2b']}}

    def test_formal_plan_is_disjoint_and_cannot_shorten_official_step_budget(self):
        from scripts.training.vizdoom_policy import validate_plan
        validate_plan(self.plan())
        formal=dict(self.plan(),phase='formal',seeds=[20261210+7919*i for i in range(20)],max_steps=350)
        validate_plan(formal)
        for change in [{'max_steps':12},{'seeds':[20261201]*20},{'seeds':formal['seeds'][:19]}]:
            with self.assertRaises(ValueError):validate_plan(dict(formal,**change))
        changed=self.plan();changed['protocol']['history_len']=0
        with self.assertRaises(ValueError):validate_plan(changed)

    def test_wire_replay_checks_the_full_request_and_paired_sampling_seed(self):
        from scripts.training.vizdoom_policy import RecordingSession,ReplaySession,sampling_seed
        class Response:
            status_code=200
            text='{"model":"test","choices":[{"message":{"role":"assistant","content":"action"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}'
        class Transport:
            def post(self,url,**kwargs):self.body=kwargs['json'];return Response()
            def close(self):pass
        transport=Transport();live=RecordingSession(20261201,transport);live.step=7
        body={'model':'test','messages':[{'role':'user','content':'image-observation'}],'temperature':1}
        live.post('http://127.0.0.1:8123/v1/chat/completions',json=body,timeout=120)
        self.assertEqual(transport.body['seed'],sampling_seed(20261201,7))
        replay=ReplaySession(20261201,live.records);replay.step=7
        self.assertEqual(replay.post('http://127.0.0.1:8123/v1/chat/completions',json=body,timeout=120).json()['model'],'test')
        replay=ReplaySession(20261201,live.records);replay.step=7
        with self.assertRaisesRegex(ValueError,'request'):
            replay.post('http://127.0.0.1:8123/v1/chat/completions',json=dict(body,temperature=.5),timeout=120)
        self.assertNotEqual(sampling_seed(20261201,7),sampling_seed(20261201,8))

    def test_policy_transport_cannot_target_an_external_service(self):
        from scripts.training.vizdoom_policy import RecordingSession
        live=RecordingSession(20261201,object())
        with self.assertRaisesRegex(ValueError,'loopback'):
            live.post('https://external.invalid/v1/chat/completions',json={},timeout=120)

    def test_rollout_replay_keeps_scripted_controls_out_of_model_evidence(self):
        from types import SimpleNamespace
        from tests.test_vizdoom_probe import Environment
        from scripts.training.vizdoom_probe import trace_control
        from scripts.training.vizdoom_policy import client_metadata
        from scripts.training.vizdoom_policy_audit import replay_policy_trace
        chunk=SimpleNamespace(parsed=True,is_noop=False,truncated=False,dropped_tokens=[],history_text='canonical-fire')
        actions=SimpleNamespace(parse_chunk=lambda text:chunk,chunk_to_vectors=lambda chunk,**kw:[[1]]*6)
        rows=list(trace_control(Environment(),actions,20261201,'fire',pause_seconds=0))
        rows[0]['actor']='fire'
        for row in rows[1:]:
            row.update(client_text='<think></think>'+row['raw_action'],wire=None)
            row['client']=client_metadata(actions,row['client_text'])
        result=replay_policy_trace(Environment(),actions,rows,self.plan(),'fire',20261201)
        self.assertEqual(result['steps_verified'],2)
        self.assertEqual(result['model_requests_verified'],0)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            replay_policy_trace(Environment(),actions,rows[:-1],self.plan(),'fire',20261201)

    def test_redirect_is_not_followed_and_error_wire_is_preserved(self):
        from scripts.training.vizdoom_policy import RecordingSession
        from types import SimpleNamespace
        class RedirectTransport:
            trust_env=True
            def post(self,url,**kwargs):
                self.seen=[url]
                if kwargs.get('allow_redirects',True):self.seen.append('http://external.invalid/model')
                return SimpleNamespace(status_code=307,text='redirect-body',url=url,history=[])
        transport=RedirectTransport();saved=[];live=RecordingSession(20261201,transport,sink=lambda r:saved.append(copy.deepcopy(r)))
        with self.assertRaisesRegex(ValueError,'redirect'):
            live.post('http://127.0.0.1:8123/v1/chat/completions',json={'model':'test'},timeout=120)
        self.assertEqual(transport.seen,['http://127.0.0.1:8123/v1/chat/completions'])
        self.assertFalse(transport.trust_env)
        self.assertEqual(saved[0]['response_text'],'redirect-body')

    def test_malformed_success_envelope_is_not_a_model_noop(self):
        from scripts.training.vizdoom_policy import RecordingSession
        from types import SimpleNamespace
        for payload in [{'choices':[]},{'choices':{}},{'model':'test','choices':[{'message':None}]}]:
            class Transport:
                def post(self,url,**kwargs):return SimpleNamespace(status_code=200,text=json.dumps(payload),url=url,history=[])
            saved=[];session=RecordingSession(20261201,Transport(),sink=lambda r:saved.append(copy.deepcopy(r)))
            with self.assertRaisesRegex(ValueError,'envelope'):
                session.post('http://127.0.0.1:8123/v1/chat/completions',json={'model':'test'},timeout=120)
            self.assertEqual(json.loads(saved[0]['response_text']),payload)

    def test_server_witness_is_bound_to_plan_seed_and_launcher(self):
        from scripts.training.vizdoom_policy import validate_server_witness
        plan=self.plan();plan['server']={'launcher_sha256':'c'*64}
        witness={'model':{'fingerprint':'a'*64},'served_name':'test-08','base_url':'http://127.0.0.1:8123/v1',
                 'plan_sha256':'b'*64,'seeds':[20261201,20261202],'launcher_sha256':'c'*64}
        validate_server_witness(witness,plan,'b'*64,'08',20261201,witness['base_url'])
        for changes in [{'plan_sha256':'x'*64},{'seeds':[20261202]},{'launcher_sha256':'d'*64}]:
            with self.assertRaisesRegex(ValueError,'witness'):
                validate_server_witness(dict(witness,**changes),plan,'b'*64,'08',20261201,witness['base_url'])

    def test_latency_uses_observation_to_engine_call_boundaries(self):
        from scripts.training.vizdoom_policy import timing_record
        value=timing_record(1_000_000,4_000_000,5_000_000)
        self.assertEqual(value['observation_to_action_start_ms'],3)
        self.assertEqual(value['observation_to_action_end_ms'],4)
        for stamps in [(4,1,5),(-1,2,3),(True,2,3)]:
            with self.assertRaises(ValueError):timing_record(*stamps)


if __name__=='__main__':unittest.main()
