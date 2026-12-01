"""CPU replay of physical transitions and every official-client model input."""
import argparse
import json
from pathlib import Path
import sys

from scripts.training.data import require,sha256_file
from scripts.training.vizdoom_contract import verify_upstream,load_upstream,clock_transition,control_action
from scripts.training.vizdoom_probe import snapshot,vectors,engine_identity
from scripts.training.vizdoom_policy import (ACTOR_SOURCES,ReplaySession,make_agent,client_metadata,
                                           policy_summary,validate_plan,validate_server_witness,timing_record)


def replay_policy_trace(env,actions,rows,plan,actor,seed,agent=None,base_url=None):
    require(rows and rows[0]['kind']=='reset' and rows[0]['seed']==seed and rows[0]['actor']==actor,
            'reset differs from frozen rollout')
    env.reset(seed=seed);require(snapshot(env)==rows[0]['state'],'reset image/state differs')
    count=requests=0
    for row in rows[1:]:
        require(row['kind']=='step' and row['index']==count and not env.done,'step coverage differs')
        require(snapshot(env)==row['before'],'current physical observation differs')
        if plan['phase']=='formal' or 'timing' in row:
            timing=row['timing']
            require(timing_record(timing['observation_ready_ns'],timing['action_start_ns'],timing['action_end_ns'])==timing,
                    'observation/action timing aggregate differs')
            if row['wire']:
                require(all(timing['observation_ready_ns']<=r['start_ns']<=r['end_ns']<=timing['action_start_ns']
                            for r in row['wire']),'request lies outside decision interval')
        if agent:
            require(isinstance(row['wire'],list) and len(row['wire'])==1,'one free-thinking request required')
            session=ReplaySession(seed,row['wire']);session.step=count;agent._session=session
            errors=agent.n_errors;text=agent.act(env.observe())
            require(agent.n_errors==errors and session.cursor==1,'model request replay failed')
            restored=agent.last_action_end_restored;requests+=1
        else:
            require(actor in ['idle','fire'] and row['wire'] is None,'scripted control contains model evidence')
            text='<think></think>'+control_action(actor);restored=False
        require(text==row['client_text'] and client_metadata(actions,text,restored)==row['client'],
                'official client output/history differs')
        planned=vectors(actions,text,env)
        require(planned==row['planned_vectors'],'planned vector mapping differs')
        info=env.step(actions.parse_chunk(text));after=snapshot(env)
        require(info==row['info'] and after==row['after'],'physical/reward transition differs')
        clock=clock_transition(row['before']['engine_tic'],after['engine_tic'],after['done'])
        require(clock==row['clock'] and planned[:clock['executed_tics']]==row['executed_vectors'],
                'actual execution prefix differs')
        count+=1
    require(1<=count<=plan['max_steps'] and (env.done or count==plan['max_steps']),'incomplete rollout')
    return {'steps_verified':count,'model_requests_verified':requests,'done':bool(env.done)}


def audit(run,output,source_root=None):
    run=Path(run);output=Path(output);require(not output.exists(),'audit output must be new')
    marker=json.loads((run/'complete.json').read_text(encoding='utf-8'))
    require(set(marker)=={'config.json','steps.jsonl','result.json','wire.jsonl'},'completion witness incomplete')
    for name,digest in marker.items():require(sha256_file(run/name)==digest,'completed rollout artifact changed')
    config=json.loads((run/'config.json').read_text(encoding='utf-8'));plan=config['plan'];validate_plan(plan)
    require(sha256_file(config['plan_path'])==config['plan_sha256'] and
            json.loads(Path(config['plan_path']).read_text(encoding='utf-8'))==plan,'frozen plan changed')
    actor,seed=config['actor'],config['seed']
    require(seed in plan['seeds'] and actor in ['08','2b','idle','fire'],'unplanned rollout')
    require(set(config['actor_sources'])==set(ACTOR_SOURCES),'actor source witness incomplete')
    require(config['actor_sources']==plan.get('actor_sources'),'frozen plan actor differs')
    for name,digest in config['actor_sources'].items():
        require(sha256_file((Path(source_root) if source_root else Path(__file__).parent)/name)==digest,
                'executed actor source changed')
    require(verify_upstream(config['upstream_root'])==config['upstream_files'],'upstream source changed')
    require(engine_identity()==config['engine'],'CPU engine/processor changed')
    if actor in plan['models']:
        validate_server_witness(config['server_witness'],plan,config['plan_sha256'],actor,seed,config['base_url'])
        require(sha256_file(config['server_witness_path'])==config['server_witness_sha256'] and
                json.loads(Path(config['server_witness_path']).read_text())==config['server_witness'] and
                config['server_witness']['base_url']==config['base_url'] and
                config['server_witness']['served_name']==plan['models'][actor]['served_name'],'server witness changed')
    else:require(config['server_witness'] is None and config['server_witness_sha256'] is None and
                 config['server_witness_path'] is None,'control has model identity')
    modules=load_upstream(config['upstream_root']);protocol=plan['protocol']
    env=modules['env'].VizDoomEnv(modules['games'].get_game(plan['game']),resolution=tuple(protocol['render']),
                                clock_mode=protocol['clock'],mouse_mode=protocol['mouse_mode'])
    agent=None
    try:
        if actor in plan['models']:
            agent=make_agent(modules,plan,actor,config['base_url'],ReplaySession(seed,[]))
        rows=[json.loads(line) for line in (run/'steps.jsonl').read_text(encoding='utf-8').splitlines()]
        wire=[json.loads(line) for line in (run/'wire.jsonl').read_text(encoding='utf-8').splitlines()]
        require(wire==[record for row in rows[1:] for record in (row.get('wire') or [])],'incremental wire witness differs')
        report=replay_policy_trace(env,modules['action'],rows,plan,actor,seed,agent,config['base_url'])
        saved=json.loads((run/'result.json').read_text(encoding='utf-8'))
        require(policy_summary(rows,env.episode_score(),actor)==saved,'complete task summary differs')
        report.update(plan_sha256=config['plan_sha256'],config_sha256=marker['config.json'],
                      steps_sha256=marker['steps.jsonl'],result_sha256=marker['result.json'],
                      auditor_sha256=sha256_file(__file__),torch_imported='torch' in sys.modules)
        output.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report));return report
    finally:
        if agent:agent.close()
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-root',type=Path)
    audit(**vars(p.parse_args()))


if __name__=='__main__':main()
