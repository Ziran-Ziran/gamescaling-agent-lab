"""Aggregate a complete frozen paired matrix; missing/error episodes are never zeros."""
import argparse
import json
import math
from pathlib import Path

from scripts.training.data import require,sha256_file
from scripts.training.vizdoom_policy import validate_plan

ACTORS=['idle','fire','08','2b']


def percentile(values,p):
    require(values and 0<=p<=1 and all(math.isfinite(v) for v in values),'finite nonempty percentile required')
    ordered=sorted(values);position=(len(ordered)-1)*p;left=math.floor(position);right=math.ceil(position)
    return ordered[left]+(ordered[right]-ordered[left])*(position-left)


def paired(model,control,seeds):
    delta=[model[s]['score']-control[s]['score'] for s in seeds]
    return {'mean_reward_delta':sum(delta)/len(seeds),'wins':sum(d>0 for d in delta),
            'ties':sum(d==0 for d in delta),'losses':sum(d<0 for d in delta)}


def aggregate_scores(seeds,rows):
    require(len(seeds)==20 and len(set(seeds))==20 and set(rows)==set(ACTORS),'complete paired coverage required')
    lookup={}
    for actor in ACTORS:
        cases=rows[actor]
        require(len(cases)==20 and {r['seed'] for r in cases}==set(seeds),'complete paired coverage required')
        for row in cases:
            require(type(row['seed']) is int and type(row['score']) in [int,float] and math.isfinite(row['score']) and
                    type(row['attack_tics']) is int and row['attack_tics']>=0,'invalid score/attack witness')
        lookup[actor]={r['seed']:r for r in cases}
    report={'complete_paired_scores':True,'episodes':80,'models':{},'actors':{},'per_seed':[]}
    for actor in ACTORS:
        cases=lookup[actor]
        report['actors'][actor]={'episodes':20,'mean_reward':sum(r['score'] for r in cases.values())/20,
                                 'attack_tics':sum(r['attack_tics'] for r in cases.values())}
    for actor in ['08','2b']:
        idle=paired(lookup[actor],lookup['idle'],seeds);fire=paired(lookup[actor],lookup['fire'],seeds)
        report['models'][actor]={'versus_idle':idle,'versus_fire':fire,
            'g1b_operational_gate':idle['mean_reward_delta']>0 and idle['wins']>=11 and
                                    report['actors'][actor]['attack_tics']>0}
    for seed in seeds:report['per_seed'].append({'seed':seed,**{a:lookup[a][seed]['score'] for a in ACTORS}})
    return report


def read_episode(episode,audit_path,plan,plan_sha,actor,seed):
    require(not (episode/'error.json').exists(),'errored episode cannot become a score')
    marker=json.loads((episode/'complete.json').read_text());audit=json.loads(audit_path.read_text())
    require(set(marker)=={'config.json','steps.jsonl','result.json','wire.jsonl'},'incomplete episode witness')
    for name,digest in marker.items():require(sha256_file(episode/name)==digest,'episode artifact changed')
    config=json.loads((episode/'config.json').read_text());result=json.loads((episode/'result.json').read_text())
    require(config['actor']==actor and config['seed']==seed and config['plan']==plan and
            config['plan_sha256']==plan_sha,'episode plan/actor/seed differs')
    require(audit['plan_sha256']==plan_sha and audit['auditor_sha256']==sha256_file(Path(__file__).with_name('vizdoom_policy_audit.py'))
            and audit['torch_imported'] is False,'independent CPU audit differs')
    for field,name in [('config_sha256','config.json'),('steps_sha256','steps.jsonl'),('result_sha256','result.json')]:
        require(audit[field]==marker[name],'audit is not bound to this artifact')
    steps=[json.loads(line) for line in (episode/'steps.jsonl').read_text().splitlines() if line][1:]
    require(len(steps)==audit['steps_verified']==result['steps'] and audit['done']==result['done'] and
            (result['done'] or len(steps)==350),'incomplete task step coverage')
    require(audit['model_requests_verified']==(len(steps) if actor in ['08','2b'] else 0),'model request coverage differs')
    require(result['score']==result['reward_sum']==result['reward_from_kills_and_death'],'reward ledger differs')
    return {'seed':seed,**result},steps


def read_warmup(job):
    wire=json.loads((job/'warmup-wire.json').read_text());parsed=json.loads((job/'warmup.json').read_text())
    elapsed=parsed['elapsed_seconds'];raw=wire['elapsed_seconds']
    require(type(elapsed) in [int,float] and type(raw) in [int,float] and
            math.isfinite(elapsed) and math.isfinite(raw) and 0<=raw<=elapsed,
            'invalid warmup timing metadata')
    require(wire['status']==parsed['status']==200 and json.loads(wire['text'])==parsed['body'],
            'warmup wire/parsed metadata differs')
    return elapsed


def summarize(plan,expect_sha256,controls,models,output):
    plan_path=Path(plan);require(sha256_file(plan_path)==expect_sha256,'frozen plan changed')
    plan=json.loads(plan_path.read_text());validate_plan(plan);require(plan['phase']=='formal','formal matrix required')
    expected_gate={'paired_idle_mean_reward_delta_gt':0,'paired_idle_strict_wins_at_least':11,
                   'actual_attack_tics_total_gt':0,'requires_all_20_model_and_paired_control_episodes':True}
    require(plan['preregistration']['g1b_gate']==expected_gate,'unregistered capability criterion')
    controls,models=Path(controls),Path(models);rows={a:[] for a in ACTORS};metrics={};warmups={a:[] for a in ['08','2b']}
    for root,count in [(controls,40),(models,40)]:
        require(json.loads((root/'complete.json').read_text())=={'plan_sha256':expect_sha256,'episodes':count},
                'matrix has missing/error jobs; do not zero-fill')
    expected_control={f'{a}-{s}' for s in plan['seeds'] for a in ['idle','fire']}
    expected_models={f'{a}-{s}' for s in plan['seeds'] for a in ['08','2b']}
    require({p.name for p in controls.iterdir() if p.is_dir()}==expected_control and
            {p.name for p in models.iterdir() if p.is_dir()}==expected_models,'unexpected/duplicate matrix jobs')
    witnesses={}
    for actor in ACTORS:
        timings={key:[] for key in ['observation_to_action_start_ms','observation_to_action_end_ms','engine_call_ms','http_ms']}
        totals={key:0 for key in ['steps','unparsed','noop','truncated','dropped_tokens','action_end_restored','partial_chunks']}
        for seed in plan['seeds']:
            job=(controls if actor in ['idle','fire'] else models)/f'{actor}-{seed}'
            episode=job if actor in ['idle','fire'] else job/'episodes'/str(seed)
            audit_path=controls/f'{actor}-{seed}-audit.json' if actor in ['idle','fire'] else job/f'audit-{seed}.json'
            if actor in ['08','2b']:
                require(json.loads((job/'complete.json').read_text())=={str(seed):sha256_file(audit_path)},'job audit binding differs')
                warmups[actor].append(read_warmup(job))
            row,steps=read_episode(episode,audit_path,plan,expect_sha256,actor,seed);rows[actor].append(row)
            witnesses[f'{actor}-{seed}']=sha256_file(audit_path)
            for key in totals:totals[key]+=row[key]
            for step in steps:
                for key in timings:
                    if key!='http_ms':timings[key].append(step['timing'][key])
                for wire in step['wire'] or []:timings['http_ms'].append((wire['end_ns']-wire['start_ns'])/1e6)
        metrics[actor]={**totals,'latency':{key:{'count':len(values),'p50':percentile(values,.5),'p95':percentile(values,.95)}
                                           for key,values in timings.items() if values}}
    report=aggregate_scores(plan['seeds'],rows)
    report.update(plan_sha256=expect_sha256,metrics=metrics,audit_witness_sha256=witnesses,
                  summarizer_sha256=sha256_file(__file__),latency_percentile_method='linear interpolation (n-1)*p',
                  startup_metadata_verification='wire/parsed consistency only; outside independent physical audit',
                  warmup_seconds={a:{'p50':percentile(v,.5),'p95':percentile(v,.95)} for a,v in warmups.items()})
    target=Path(output);require(not target.exists(),'summary output must be new')
    target.write_text(json.dumps(report,indent=2)+'\n');return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','controls','models','output']:parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--expect-sha256',required=True)
    result=summarize(**vars(parser.parse_args()))
    print(json.dumps({key:result[key] for key in ['episodes','actors','models','plan_sha256']}))


if __name__=='__main__':main()
