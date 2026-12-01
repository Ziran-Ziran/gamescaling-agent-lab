"""A separately budgeted raw auto-reasoning variant; never reads target contents."""
import argparse
import copy
import json
from pathlib import Path
import shutil

from scripts.training.data import require,sha256_file
from scripts.training.gamer_constraint_cases import validate_selection


def prepare(parent,references,output):
    manifest=json.loads(Path(parent).read_text(encoding='utf-8'))
    require(manifest['seeds'],'one parent seed required')
    result=copy.deepcopy(manifest);result['seeds']=manifest['seeds'][:1]
    result['conditions']=[]
    for condition in manifest['conditions']:
        if condition.get('decoder','none')!='none' or condition['sample']:continue
        require(condition['reasoning'] is False and 'raw-' in condition['id'],'expected raw empty-think parent conditions')
        for name,reasoning in [('empty-',False),('auto-',True)]:
            row=copy.deepcopy(condition);row.update(id=row['id'].replace('raw-',name),reasoning=reasoning,decoder='none',seeds=result['seeds'])
            result['conditions'].append(row)
    require(result['conditions'],'no raw parent conditions')
    result.update(max_new_tokens=512,per_request_max_seconds=10,
                  variant='matched-auto-greedy-budget10-v1',variant_parent_sha256=sha256_file(parent),
                  variant_generator_sha256=sha256_file(__file__))
    result['comparison_pairs']=[[c['id'],c['id'].replace('empty-','auto-')]
                                for c in result['conditions'] if 'empty-' in c['id']]
    validate_selection(result)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'cases.json').write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
    shutil.copyfile(references,output/'references.json')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['parent','references','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();manifest=prepare(**vars(args))
    print(json.dumps({'cases':len(manifest['cases']),'manifest_sha256':sha256_file(args.output/'cases.json')}))


if __name__=='__main__':main()
