"""CPU engineering controls in a pinned official ViZDoom environment."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time

from scripts.training.data import require,sha256_file
from scripts.training.vizdoom_contract import (load_upstream,verify_upstream,engineering_seed,
                                             control_action,clock_transition)


def snapshot(env):
    image=env.observe().convert('RGB')
    return {'rgb_sha256':hashlib.sha256(image.tobytes()).hexdigest(),'size':list(image.size),
            'engine_tic':int(env.game.get_episode_time()),'variables':env.game_variables(),
            'total_reward':float(env.game.get_total_reward()),'done':bool(env.done)}


def vectors(actions,raw,env):
    return actions.chunk_to_vectors(actions.parse_chunk(raw),mouse_mode=getattr(env,'mouse_mode','projective'),
             turn_deg_per_full_x=getattr(env,'turn_deg_per_full_x',90),
             look_deg_per_full_y=getattr(env,'look_deg_per_full_y',45))


def trace_control(env,actions,seed,policy,max_steps=350,pause_seconds=.05):
    engineering_seed(seed);require(type(max_steps) is int and 1<=max_steps<=350,'bounded engineering steps required')
    env.reset(seed=seed);before=snapshot(env)
    time.sleep(pause_seconds)
    require(snapshot(env)==before,'paused engine advanced without an action')
    yield {'kind':'reset','seed':seed,'policy':policy,'pause_seconds':pause_seconds,'state':before}
    for index in range(max_steps):
        require(not before['done'],'cannot act after terminal state')
        raw=control_action(policy);planned=vectors(actions,raw,env)
        info=env.step(actions.parse_chunk(raw));after=snapshot(env)
        clock=clock_transition(before['engine_tic'],after['engine_tic'],after['done'])
        yield {'kind':'step','index':index,'before':before,'raw_action':raw,
               'planned_vectors':planned,'executed_vectors':planned[:clock['executed_tics']],
               'info':info,'after':after,'clock':clock}
        before=after
        if after['done']:break


def engine_identity():
    import vizdoom
    root=Path(vizdoom.__file__).parent
    names=['vizdoom','vizdoom.pk3','freedoom2.wad']+[p.name for p in root.glob('vizdoom*.so')]
    return {'version':importlib.metadata.version('vizdoom'),
            'files':{name:sha256_file(root/name) for name in names},
            'numpy':importlib.metadata.version('numpy'),'Pillow':importlib.metadata.version('Pillow')}


def summarize(rows,score):
    require(len(rows)>1,'nonempty episode required')
    steps=rows[1:];kills=max(r['after']['variables'].get('KILLCOUNT',0) for r in steps)
    dead=any(r['after']['variables'].get('HEALTH',100)<=0 for r in steps)
    result={'steps':len(steps),'done':rows[-1]['after']['done'],'score':float(score),
            'reward_sum':sum(r['info']['reward'] for r in steps),'kills':kills,'dead':dead,
            'reward_from_kills_and_death':kills-int(dead),
            'partial_chunks':sum(r['clock']['executed_tics']<6 for r in steps),
            'torch_imported':'torch' in sys.modules,'execution':'cpu-engine-only'}
    require(math.isfinite(result['score']) and result['score']==result['reward_sum']==result['reward_from_kills_and_death'],
            'reward differs from independent kill/death events')
    return result


def run(upstream,seed,policy,output,max_steps=350):
    engineering_seed(seed);identity=verify_upstream(upstream)
    modules=load_upstream(upstream);env=modules['env'].VizDoomEnv(modules['games'].get_game('defend_the_line'))
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    config={'upstream_root':str(Path(upstream).resolve()),'upstream_files':identity,
            'game':'defend_the_line','seed':seed,'policy':policy,'max_steps':max_steps,
            'engine':engine_identity(),'python':sys.version,'execution':'cpu-engine-only',
            'actor_source_sha256':{name:sha256_file(Path(__file__).parent/name) for name in
                                    ['vizdoom_probe.py','vizdoom_contract.py','data.py']}}
    (output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    rows=[]
    try:
        with (output/'steps.jsonl').open('x',encoding='utf-8') as log:
            for row in trace_control(env,modules['action'],seed,policy,max_steps):
                log.write(json.dumps(row)+'\n');log.flush();rows.append(row)
        summary=summarize(rows,env.episode_score())
        (output/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        marker={name:sha256_file(output/name) for name in ['config.json','steps.jsonl','result.json']}
        (output/'complete.json').write_text(json.dumps(marker,indent=2),encoding='utf-8')
        print(json.dumps(summary));return summary
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--policy',choices=['idle','fire','spin_fire'],required=True)
    p.add_argument('--max-steps',type=int,default=350)
    run(**vars(p.parse_args()))


if __name__=='__main__':main()
