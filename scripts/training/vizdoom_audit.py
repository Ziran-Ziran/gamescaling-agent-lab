"""Independent CPU replay of recorded official ViZDoom engineering actions."""
import argparse
import json
from pathlib import Path
import sys

from scripts.training.data import require,sha256_file
from scripts.training.vizdoom_contract import load_upstream,verify_upstream,clock_transition,control_action,engineering_seed
from scripts.training.vizdoom_probe import snapshot,vectors,engine_identity,summarize


def replay_trace(env,actions,rows,max_steps=350):
    require(rows and rows[0]['kind']=='reset','reset witness required')
    require(type(max_steps) is int and 1<=max_steps<=350,'bounded engineering steps required')
    engineering_seed(rows[0]['seed']);expected_action=control_action(rows[0]['policy'])
    env.reset(seed=rows[0]['seed'])
    require(snapshot(env)==rows[0]['state'],'reset differs from recorded state')
    count=0
    for row in rows[1:]:
        require(row['kind']=='step' and row['index']==count,'step coverage differs')
        require(row['raw_action']==expected_action,'recorded action differs from frozen policy')
        require(not env.done and snapshot(env)==row['before'],'state transition starts from wrong frame')
        planned=vectors(actions,row['raw_action'],env)
        require(planned==row['planned_vectors'],'planned vectors changed')
        info=env.step(actions.parse_chunk(row['raw_action']));after=snapshot(env)
        require(info==row['info'] and after==row['after'],'recorded state/reward transition differs')
        require(clock_transition(row['before']['engine_tic'],after['engine_tic'],after['done'])==row['clock'],
                'recorded clock transition differs')
        require(planned[:row['clock']['executed_tics']]==row['executed_vectors'],'executed vector prefix changed')
        count+=1
    require(1<=count<=max_steps and (env.done or count==max_steps),'incomplete episode coverage')
    return {'steps_verified':count,'done':bool(env.done),'execution':'cpu-replay-only'}


def verified_summary(saved,rows,score):
    actual=summarize(rows,score)
    require(saved==actual,'episode summary differs from replayed events')
    return actual


def audit(run,output,source_root=None):
    run=Path(run);output=Path(output)
    marker=json.loads((run/'complete.json').read_text(encoding='utf-8'))
    require(set(marker)=={'config.json','steps.jsonl','result.json'},'completion witness incomplete')
    for name,digest in marker.items():require(sha256_file(run/name)==digest,'completed artifact changed')
    config=json.loads((run/'config.json').read_text(encoding='utf-8'))
    require(config['game']=='defend_the_line' and config['execution']=='cpu-engine-only','unknown engineering configuration')
    require(set(config['actor_source_sha256'])=={'vizdoom_probe.py','vizdoom_contract.py','data.py'},
            'actor source witness incomplete')
    require(verify_upstream(config['upstream_root'])==config['upstream_files'],'upstream identity changed')
    require(engine_identity()==config['engine'],'engine identity changed')
    for name,digest in config['actor_source_sha256'].items():
        require(sha256_file((Path(source_root) if source_root else Path(__file__).parent)/name)==digest,
                'executed actor source changed')
    modules=load_upstream(config['upstream_root']);env=modules['env'].VizDoomEnv(modules['games'].get_game(config['game']))
    try:
        rows=[json.loads(line) for line in (run/'steps.jsonl').read_text(encoding='utf-8').splitlines()]
        require(rows[0]['seed']==config['seed'] and rows[0]['policy']==config['policy'],'reset provenance changed')
        result=replay_trace(env,modules['action'],rows,config['max_steps'])
        saved=json.loads((run/'result.json').read_text(encoding='utf-8'))
        verified_summary(saved,rows,env.episode_score())
        result.update(config_sha256=marker['config.json'],steps_sha256=marker['steps.jsonl'],
                      result_sha256=marker['result.json'],torch_imported='torch' in sys.modules,
                      auditor_sha256=sha256_file(__file__))
        require(not output.exists(),'audit output must be new')
        output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result));return result
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-root',type=Path)
    audit(**vars(p.parse_args()))


if __name__=='__main__':main()
