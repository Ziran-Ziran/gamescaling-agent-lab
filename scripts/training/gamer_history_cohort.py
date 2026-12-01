"""Freeze an explicitly supplemental expert-history panel; never collect new actions."""
import argparse
import json
from pathlib import Path

from scripts.training.data import require, sha256_file
from scripts.training.gamer_cases import audited_rows, case_from_row


def select_history(rows, limit):
    selected = {}
    for row in rows:
        if row['history'] and row['frame_id'] <= 3:
            selected[row['episode_id']] = row
    require(len(selected) >= limit, 'not enough recorded-history episodes')
    return list(selected.values())[:limit]


def prepare(root, template, output, limit=8):
    rows, witness = audited_rows(root)
    selected = select_history(rows, limit)
    cases = [case_from_row(row,'history',root) for row in selected]
    conditions = [dict(id='history'+str(n), panel='history', explicit=True,
                       reasoning=True, history_len=n, sample=True) for n in [0,1,3]]
    conditions.append(dict(id='history3-nothink',panel='history',explicit=True,
                           reasoning=False,history_len=3,sample=True))
    manifest = {'schema_version':1,'cases':cases,'conditions':conditions,'seeds':[20261201,20261202],
                'template_sha256':sha256_file(template),
                'selection':'supplemental first 8 expert episodes with actual history; last frame_id<=3; all available episodes retained',
                'reference_kind':'expert-action-agreement',
                'sampling':{'top_k':50,'top_p':1.0,'temperature':1.0},
                'max_new_tokens':2048,'per_request_max_seconds':30,
                'stop_policy':'retain every planned semantic failure; abort runtime/hardware failures',
                'source_witnesses':{'history':{k:v for k,v in witness.items() if k!='report'}}}
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'cases.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8',newline='\n')
    references={case['case_id']:{'action':row['action'],'kind':'expert-action-agreement'}
                for case,row in zip(cases,selected)}
    (output/'references.json').write_text(json.dumps(references,indent=2),encoding='utf-8',newline='\n')
    (output/'source-audit.json').write_text(json.dumps(witness,indent=2),encoding='utf-8',newline='\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','template','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();manifest=prepare(**vars(args))
    print(json.dumps({'cases':len(manifest['cases']),'manifest_sha256':sha256_file(args.output/'cases.json'),
                      'past_action_counts':[len(c['history']) for c in manifest['cases']]}))


if __name__=='__main__': main()
