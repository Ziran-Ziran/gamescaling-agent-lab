"""Eval-only one-chunk counterfactuals from audited toy-world snapshots.

Never a live rollout, desktop input, training label injection or actual-history
commit. Model outputs and original reference-agreement scores remain untouched.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from scripts.training.data import read_jsonl,require,sha256_file
from scripts.training.feedback import audit_feedback_episodes,content_hash,reward_from_events
from scripts.training.gamer_compare import assess
from scripts.training.headless import HeadlessGame
from scripts.training.metrics import action_signature


def replay_suggestion(full_text,case,state):
    require(state['episode_id']==case['episode_id'] and state['step_count']==case['frame_id']
            and state['clock_id']==case['clock']['id'] and state['variant']==case['task']
            and state['done'] is False,'counterfactual snapshot does not match observed case')
    score=assess(full_text,case)
    result={'replayed':False,'rejection':score['rejection'],'control_valid':score['control_valid'],
            'text_noop':score['noop'],'goal':False,'hazard':False,'key':False,'no_motion':None,
            'reward':None,'execution':'counterfactual-only','state_before_sha256':content_hash(state)}
    if not score['control_valid']:return result
    after,events=HeadlessGame.replay_snapshot(state,score['action'])
    require(content_hash(state)==result['state_before_sha256'],'source snapshot was mutated')
    result.update(replayed=True,goal='goal' in events,hazard='hazard' in events,key='key' in events,
                  no_motion=after['player']==state['player'],reward=reward_from_events(events),
                  events=events,counterfactual_state_after_sha256=content_hash(after))
    return result


def evaluate(manifest_path,audit_report,run_paths,output):
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    audit=json.loads(Path(audit_report).read_text(encoding='utf-8'))
    require(audit['manifest_sha256']==sha256_file(manifest_path),'primary audit/manifest identity mismatch')
    witnesses={(v['config_sha256'],v['results_sha256']) for v in audit['evidence']}
    require(len(witnesses)==len(audit['evidence'])==len(run_paths),'primary run witness count mismatch')
    seen=set();rows=[]
    for path in map(Path,run_paths):
        key=(sha256_file(path/'config.json'),sha256_file(path/'results.jsonl'))
        require(key in witnesses and key not in seen,'missing, modified or duplicate primary run')
        seen.add(key)
        config=json.loads((path/'config.json').read_text(encoding='utf-8'))
        require(config['manifest']==manifest and config['model']['fingerprint']==audit['model_fingerprint'],
                'primary run configuration changed')
        rows.extend(read_jsonl(path/'results.jsonl'))
    require(seen==witnesses and len(rows)==audit['requests'],'incomplete primary result coverage')
    frames={};cached={}
    for panel,witness in manifest['source_witnesses'].items():
        root=Path(witness['root']);source=root/'episodes.jsonl'
        require(sha256_file(source)==witness['episodes_sha256'],'source trajectory identity changed')
        if str(root) not in cached:
            episodes=list(read_jsonl(source))
            audit_feedback_episodes(episodes,root)  # Includes render/physics/reward/actual-action provenance.
            cached[str(root)]={(e['episode_id'],f['frame_id']):f for e in episodes for f in e['frames']}
        frames[panel]=cached[str(root)]
    cases={c['case_id']:c for c in manifest['cases']};reference={}
    for cid,case in cases.items():
        frame=frames[case['panel']][case['episode_id'],case['frame_id']]
        require(frame['rgb']['sha256']==case['rgb']['sha256'],'snapshot RGB source mismatch')
        before=frame['feedback']['state_before']
        after,events=HeadlessGame.replay_snapshot(before,frame['actual_action']['text'])
        require(content_hash(after)==frame['feedback']['state_after_sha256'],'recorded physics replay changed')
        reference[cid]=(frame,before,events)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    groups=defaultdict(lambda:defaultdict(int));strata=defaultdict(lambda:defaultdict(int))
    with (output/'counterfactual-rows.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
        for row in rows:
            case=cases[row['case_id']];frame,before,ref_events=reference[row['case_id']]
            score=assess(row['full_text'],case)
            require(row.get('runtime_error') is None and all(row[k]==v for k,v in score.items()),'primary score/output mismatch')
            result=replay_suggestion(row['full_text'],case,before)
            result.update(case_id=row['case_id'],condition=row['condition'],seed=row['seed'],
                 exact_reference=bool(score['strict_valid'] and action_signature(score['action'])==action_signature(frame['actual_action']['text'])),
                 reference_goal='goal' in ref_events,reference_key='key' in ref_events)
            for summary in [groups[row['condition']],strata[row['condition']+':'+case['task']]]:
                summary['requests']+=1;summary['rejected']+=not result['replayed']
                for field in ['replayed','goal','hazard','key','no_motion','text_noop','exact_reference','reference_goal','reference_key']:
                    summary[field]+=bool(result[field])
            stream.write(json.dumps(result)+'\n')
    report={'requests':len(rows),'groups':{k:dict(v) for k,v in groups.items()},
            'by_task':{k:dict(v) for k,v in strata.items()},'primary_audit_sha256':sha256_file(audit_report),
            'manifest_sha256':sha256_file(manifest_path),'model_fingerprint':audit['model_fingerprint'],
            'counterfactual_rows_sha256':sha256_file(output/'counterfactual-rows.jsonl'),
            'source_sha256':{name:sha256_file(Path(__file__).parent/name) for name in
                             ['gamer_outcomes.py','headless.py','feedback.py','gamer_compare.py','data.py','metrics.py']},
            'torch_imported':'torch' in sys.modules,
            'scope':'post-hoc one-chunk detached toy-world replay, not live episodes or game success; invalid outputs rejected without fallback'}
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifest','audit-report','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--runs',nargs='+',type=Path,required=True)
    args=p.parse_args();evaluate(args.manifest,args.audit_report,args.runs,args.output)


if __name__=='__main__':main()
