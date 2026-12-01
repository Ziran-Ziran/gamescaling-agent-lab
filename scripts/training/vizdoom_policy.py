"""Frozen official-client ViZDoom rollouts with exact local HTTP witnesses."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

from scripts.training.data import require,sha256_file
from scripts.training.vizdoom_contract import load_upstream,verify_upstream,ENGINEERING_SEEDS,control_action,clock_transition
from scripts.training.vizdoom_probe import snapshot,vectors,engine_identity,summarize

ACTOR_SOURCES=['vizdoom_policy.py','vizdoom_probe.py','vizdoom_contract.py','data.py']
PROTOCOL={'clock':'pdq','render':[1280,720],'resize':[854,480],'history_len':5,'history_reasoning_len':0,
          'temperature':1,'max_tokens':96,'reasoning_max_tokens':2048,'reasoning_style':'free',
          'mouse_mode':'projective','request_seed_policy':'sha256-episode-step-v1',
          'history_representation':'official-raw-body-not-normalized-execution'}


def validate_plan(plan):
    require(plan['game']=='defend_the_line' and plan['phase'] in ['engineering','formal'],'unknown task/phase')
    require(plan.get('protocol')==PROTOCOL and type(plan['max_steps']) is int,'fixed official protocol required')
    seeds=plan['seeds']
    require(all(type(s) is int and 0<s<2**32 for s in seeds) and len(set(seeds))==len(seeds),'unique uint32 seeds required')
    if plan['phase']=='engineering':
        require(seeds==list(ENGINEERING_SEEDS) and plan['max_steps']==12,'frozen engineering plan required')
    else:
        require(len(seeds)==20 and not set(seeds)&set(ENGINEERING_SEEDS) and plan['max_steps']==350,
                'formal plan requires 20 disjoint seeds and official step budget')
    require(set(plan['models'])=={'08','2b'},'both original model identities required')
    for row in plan['models'].values():
        require(isinstance(row['fingerprint'],str) and len(row['fingerprint'])==64 and
                isinstance(row['served_name'],str) and row['served_name'],'model identity required')


def sampling_seed(seed,index):
    require(type(seed) is type(index) is int and seed>0 and index>=0,'integer sampling coordinates required')
    return int.from_bytes(hashlib.sha256(f'vizdoom-request-v1:{seed}:{index}'.encode()).digest()[:4],'big')%(2**31)


def timing_record(observed,start,end):
    require(all(type(t) is int for t in [observed,start,end]) and 0<=observed<=start<=end,
            'invalid observation/action monotonic timing')
    return {'observation_ready_ns':observed,'action_start_ns':start,'action_end_ns':end,
            'observation_to_action_start_ms':(start-observed)/1e6,
            'observation_to_action_end_ms':(end-observed)/1e6,'engine_call_ms':(end-start)/1e6}


def local_endpoint(url):
    parsed=urlsplit(url)
    require(parsed.scheme=='http' and parsed.hostname in ['127.0.0.1','localhost','::1']
            and not parsed.username and not parsed.password,'only HTTP loopback model service supported')


def validate_server_witness(witness,plan,plan_sha,actor,seed,base_url):
    require(witness['model']['fingerprint']==plan['models'][actor]['fingerprint'] and
            witness['served_name']==plan['models'][actor]['served_name'] and witness['base_url']==base_url,
            'server witness model/endpoint differs')
    require(witness['plan_sha256']==plan_sha and seed in witness['seeds'] and
            set(witness['seeds'])<=set(plan['seeds']) and
            witness['launcher_sha256']==plan['server']['launcher_sha256'],'server witness plan/seed/launcher differs')


def validate_response(record,model):
    require(not 300<=record['response_status']<400,'model redirect refused')
    require(record['response_status']==200,'model HTTP response failed')
    try:payload=json.loads(record['response_text'])
    except (TypeError,ValueError) as exc:raise ValueError('invalid model response envelope: JSON') from exc
    require(isinstance(payload,dict) and payload.get('model')==model,'invalid model response envelope: model')
    choices=payload.get('choices')
    require(isinstance(choices,list) and len(choices)==1 and isinstance(choices[0],dict),'invalid model response envelope: choices')
    choice=choices[0];message=choice.get('message');usage=payload.get('usage')
    require(isinstance(message,dict) and message.get('role')=='assistant' and
            (message.get('content') is None or isinstance(message.get('content'),str)) and
            choice.get('finish_reason') in ['stop','length'],'invalid model response envelope: message/finish')
    require(isinstance(usage,dict) and type(usage.get('prompt_tokens')) is int and usage['prompt_tokens']>0 and
            type(usage.get('completion_tokens')) is int and usage['completion_tokens']>=0,
            'invalid model response envelope: usage')
    return payload


class RecordingSession:
    def __init__(self,seed,transport=None,sink=None):
        if transport is None:
            import requests
            transport=requests.Session()
        if hasattr(transport,'trust_env'):transport.trust_env=False
        self.seed=seed;self.step=0;self.transport=transport;self.records=[];self.sink=sink

    def post(self,url,**kwargs):
        local_endpoint(url);body=dict(kwargs['json'],seed=sampling_seed(self.seed,self.step))
        record={'request':body,'timeout':kwargs['timeout'],'start_ns':time.perf_counter_ns(),
                'step':self.step,'allow_redirects':False,'direct_connection':True}
        self.records.append(record)
        try:
            response=self.transport.post(url,**dict(kwargs,json=body,allow_redirects=False))
            record.update(response_status=response.status_code,response_text=response.text,
                          response_url=getattr(response,'url',url),redirects_followed=len(getattr(response,'history',[])))
            require(record['response_url']==url and record['redirects_followed']==0,'model redirect refused')
            validate_response(record,body['model'])
            return response
        except Exception as exc:
            record['error']=type(exc).__name__+': '+str(exc);raise
        finally:
            record['end_ns']=time.perf_counter_ns()
            if self.sink:self.sink(record)

    def close(self):self.transport.close()


class SavedResponse:
    def __init__(self,record):self.status_code=record['response_status'];self.text=record['response_text']
    def raise_for_status(self):require(self.status_code==200,'recorded model request failed')
    def json(self):return json.loads(self.text)


class ReplaySession:
    def __init__(self,seed,records):self.seed=seed;self.step=0;self.records=records;self.cursor=0
    def post(self,url,**kwargs):
        local_endpoint(url);require(self.cursor<len(self.records),'extra model request during replay')
        record=self.records[self.cursor];self.cursor+=1
        expected=dict(kwargs['json'],seed=sampling_seed(self.seed,self.step))
        require(record['request']==expected and record['timeout']==kwargs['timeout'],'model input request differs')
        require(record['start_ns']<=record['end_ns'] and 'error' not in record,'invalid request completion witness')
        require(record['step']==self.step and record['allow_redirects'] is False and record['direct_connection'] is True and
                record['response_url']==url and record['redirects_followed']==0,'model redirect/proxy witness differs')
        validate_response(record,expected['model'])
        return SavedResponse(record)
    def close(self):pass


def make_agent(modules,plan,key,base_url,session):
    local_endpoint(base_url)
    package=modules['env'].__package__
    Agent=importlib.import_module(package+'.agent').DoomPolicyAgent
    prompts=importlib.import_module(package+'.prompts')
    spec=modules['games'].get_game(plan['game'])
    protocol=plan['protocol']
    agent=Agent(model=plan['models'][key]['served_name'],base_url=base_url,api_key='EMPTY',
                system_prompt=prompts.build_system_prompt(spec,'oga',reasoning=True),
                history_len=protocol['history_len'],history_reasoning_len=protocol['history_reasoning_len'],
                temperature=protocol['temperature'],max_tokens=protocol['max_tokens'],resize_to=tuple(protocol['resize']),
                reasoning=True,reasoning_style=protocol['reasoning_style'],reasoning_max_tokens=protocol['reasoning_max_tokens'],
                api_flavor='vllm',timeout=120)
    agent._session.close();agent._session=session;return agent


def client_metadata(actions,text,restored=False):
    chunk=actions.parse_chunk(text)
    return {'parsed':bool(chunk.parsed),'noop':bool(chunk.is_noop),'truncated':bool(chunk.truncated),
            'dropped_tokens':chunk.dropped_tokens,'history_action':chunk.history_text,'action_end_restored':bool(restored)}


def policy_summary(rows,score,key):
    result=summarize(rows,score);steps=rows[1:]
    result.update(execution='scripted-control-cpu' if key in ['idle','fire'] else 'original-cpt-vllm-environment',
                  unparsed=sum(not r['client']['parsed'] for r in steps),
                  noop=sum(r['client']['noop'] for r in steps),
                  truncated=sum(r['client']['truncated'] for r in steps),
                  dropped_tokens=sum(len(r['client']['dropped_tokens']) for r in steps),
                  action_end_restored=sum(r['client']['action_end_restored'] for r in steps),
                  attack_tics=sum(r['info']['attack_tics'] for r in steps))
    return result


def run(plan,expect_sha256,upstream,actor,seed,output,base_url=None,server_witness=None):
    plan_path=Path(plan);require(sha256_file(plan_path)==expect_sha256,'frozen plan changed')
    plan=json.loads(plan_path.read_text(encoding='utf-8'));validate_plan(plan)
    require(seed in plan['seeds'] and actor in ['08','2b','idle','fire'],'unplanned rollout')
    require(not Path(output).exists(),'rollout output must be new')
    actor_sources={name:sha256_file(Path(__file__).parent/name) for name in ACTOR_SOURCES}
    require(plan.get('actor_sources')==actor_sources,'actor source differs from frozen plan')
    witness=None
    if actor in plan['models']:
        from scripts.training.hf_backend import require_guard
        require_guard();local_endpoint(base_url)
        require(server_witness is not None,'model server identity witness required')
        witness=json.loads(Path(server_witness).read_text(encoding='utf-8'))
        validate_server_witness(witness,plan,expect_sha256,actor,seed,base_url)
    source=verify_upstream(upstream);modules=load_upstream(upstream)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    config={'plan':plan,'plan_sha256':expect_sha256,'plan_path':str(plan_path.resolve()),
            'upstream_root':str(Path(upstream).resolve()),'upstream_files':source,'actor':actor,'seed':seed,
            'engine':engine_identity(),'base_url':base_url,'server_witness':witness,
            'server_witness_sha256':sha256_file(server_witness) if server_witness else None,
            'server_witness_path':str(Path(server_witness).resolve()) if server_witness else None,
            'actor_sources':actor_sources}
    (output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    protocol=plan['protocol']
    env=modules['env'].VizDoomEnv(modules['games'].get_game(plan['game']),resolution=tuple(protocol['render']),
                                clock_mode=protocol['clock'],mouse_mode=protocol['mouse_mode'])
    agent=None;session=None;rows=[];wire_log=None
    try:
        wire_log=(output/'wire.jsonl').open('x',encoding='utf-8')
        def persist_wire(record):wire_log.write(json.dumps(record)+'\n');wire_log.flush()
        if actor in plan['models']:
            session=RecordingSession(seed,sink=persist_wire);agent=make_agent(modules,plan,actor,base_url,session)
        env.reset(seed=seed);before=snapshot(env)
        with (output/'steps.jsonl').open('x',encoding='utf-8') as log:
            def emit(row):log.write(json.dumps(row)+'\n');log.flush();rows.append(row)
            emit({'kind':'reset','seed':seed,'actor':actor,'state':before})
            for index in range(plan['max_steps']):
                require(not before['done'],'cannot act after terminal state')
                image=env.observe();observed_ns=time.perf_counter_ns()
                if agent:
                    session.step=index;start=len(session.records);errors=agent.n_errors
                    try:text=agent.act(image)
                    except Exception as exc:
                        emit({'kind':'error','index':index,'before':before,'wire':session.records[start:],
                              'error':type(exc).__name__+': '+str(exc)})
                        raise
                    wire=session.records[start:]
                    if agent.n_errors!=errors:
                        emit({'kind':'error','index':index,'before':before,'wire':wire,'client_text':text})
                        raise RuntimeError('model request failed; no environment fallback was executed')
                    require(len(wire)==1,'free-thinking condition requires one request')
                else:text='<think></think>'+control_action(actor);wire=None
                chunk=modules['action'].parse_chunk(text);planned=vectors(modules['action'],text,env)
                action_start_ns=time.perf_counter_ns();info=env.step(chunk);action_end_ns=time.perf_counter_ns()
                after=snapshot(env)
                clock=clock_transition(before['engine_tic'],after['engine_tic'],after['done'])
                emit({'kind':'step','index':index,'before':before,'client_text':text,'wire':wire,
                      'client':client_metadata(modules['action'],text,agent.last_action_end_restored if agent else False),
                      'timing':timing_record(observed_ns,action_start_ns,action_end_ns),
                      'planned_vectors':planned,'executed_vectors':planned[:clock['executed_tics']],
                      'info':info,'after':after,'clock':clock})
                before=after
                print(json.dumps({'step':index,'actor':actor,'seed':seed,'reward':info['reward'],'done':after['done']}),flush=True)
                if after['done']:break
        result=policy_summary(rows,env.episode_score(),actor)
        (output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        marker={name:sha256_file(output/name) for name in ['config.json','steps.jsonl','result.json','wire.jsonl']}
        (output/'complete.json').write_text(json.dumps(marker,indent=2),encoding='utf-8')
        return result
    except Exception as exc:
        (output/'error.json').write_text(json.dumps({'error':type(exc).__name__+': '+str(exc),
                     'completed_steps':sum(r['kind']=='step' for r in rows)}),encoding='utf-8')
        raise
    finally:
        if wire_log:wire_log.close()
        if agent:agent.close()
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','upstream','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expect-sha256',required=True);p.add_argument('--actor',choices=['08','2b','idle','fire'],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--base-url');p.add_argument('--server-witness',type=Path)
    print(json.dumps(run(**vars(p.parse_args()))))


if __name__=='__main__':main()
