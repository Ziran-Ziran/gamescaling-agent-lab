"""Freeze the same-current-frame past-context ablation without reading targets."""
import argparse
import copy
import json
from pathlib import Path
import shutil

from scripts.training.data import require,sha256_file
from scripts.training.gamer_constraint_cases import validate_selection


def prepare(parent,references,output):
    result=copy.deepcopy(json.loads(Path(parent).read_text(encoding='utf-8')))
    candidates=[c for c in result['conditions'] if c['panel']=='history' and c['sample'] is False
                and c['reasoning'] is False and c.get('decoder','none')=='none' and c['history_len']==1]
    require(len(candidates)==1 and result['seeds'],'one raw greedy real-history parent required')
    require(any(c['panel']=='history' and c['history'] for c in result['cases']),'real past observations required')
    result['seeds']=result['seeds'][:1];result['conditions']=[]
    for length in [0,1]:
        condition=copy.deepcopy(candidates[0])
        condition.update(id=f'history{length}-greedy',history_len=length,seeds=result['seeds'])
        result['conditions'].append(condition)
    result.update(variant='same-current-past-context-greedy-v1',variant_parent_sha256=sha256_file(parent),
                  variant_generator_sha256=sha256_file(__file__),comparison_pairs=[['history0-greedy','history1-greedy']])
    validate_selection(result)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'cases.json').write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
    shutil.copyfile(references,output/'references.json')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['parent','references','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();result=prepare(**vars(args))
    print(json.dumps({'history_cases':sum(c['panel']=='history' for c in result['cases']),
                      'manifest_sha256':sha256_file(args.output/'cases.json')}))


if __name__=='__main__':main()
