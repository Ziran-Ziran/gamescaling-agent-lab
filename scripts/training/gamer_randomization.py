"""Explicit per-case paired seeds and a separately frozen sensitivity panel."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.training.data import require, sha256_file


def request_seed(base_seed,case_id,policy='shared-v1'):
    require(type(base_seed) is int and isinstance(case_id,str),'integer seed and case identity required')
    if policy=='shared-v1': return base_seed
    require(policy=='per-case-sha256-v1','unknown seed policy')
    return int.from_bytes(hashlib.sha256(f'{base_seed}:{case_id}'.encode()).digest()[:4],'big') & 0x7fffffff


def prepare(parent, references, output,seed_start=20261203,seed_count=4,exclude_greedy=False):
    require(type(seed_start) is int and seed_start>=0 and type(seed_count) is int and 1<=seed_count<=32,'bounded positive seed count required')
    manifest=json.loads(Path(parent).read_text(encoding='utf-8'))
    refs=json.loads(Path(references).read_text(encoding='utf-8'))
    manifest['cases']=[c for c in manifest['cases'] if c['panel']=='controls']
    manifest['conditions']=[c for c in manifest['conditions'] if c['panel']=='controls']
    if exclude_greedy:manifest['conditions']=[c for c in manifest['conditions'] if c['sample']]
    manifest['source_witnesses']={'controls':manifest['source_witnesses']['controls']}
    manifest['parent_manifest_sha256']=sha256_file(parent)
    manifest['seeds']=list(range(seed_start,seed_start+seed_count))
    manifest['seed_policy']='per-case-sha256-v1'
    manifest['selection']='same 24 revealed controls frames; exploratory randomization sensitivity, not new held-out tasks'
    for condition in manifest['conditions']:
        if not condition['sample']:condition['seeds']=[manifest['seeds'][0]]
        else:condition.pop('seeds',None)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'cases.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8',newline='\n')
    (output/'references.json').write_text(json.dumps({c['case_id']:refs[c['case_id']] for c in manifest['cases']},indent=2),encoding='utf-8',newline='\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['parent','references','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed-start',type=int,default=20261203)
    p.add_argument('--seed-count',type=int,default=4)
    p.add_argument('--exclude-greedy',action='store_true')
    args=p.parse_args();manifest=prepare(**vars(args))
    print(json.dumps({'manifest_sha256':sha256_file(args.output/'cases.json'),
                      'cases':len(manifest['cases']),'seeds':manifest['seeds']}))


if __name__=='__main__':main()
