"""Freeze development, genuine-history and previously unused reach saved frames."""
import argparse
import copy
import json
from pathlib import Path

from scripts.training.data import require,sha256_file
from scripts.training.gamer_cases import audited_rows,case_from_row


def select_fresh(rows,known_cases,limit):
    require(type(limit) is int and 1<=limit<=64,'bounded fresh-frame count required')
    episodes={c['episode_id'] for c in known_cases}
    seen={rgb['sha256'] for c in known_cases for rgb in [c['rgb'],*[h['rgb'] for h in c['history']]]}
    selected=[]
    for row in rows:
        if row['task']=='reach' and not row['history'] and row['episode_id'] not in episodes and row['rgb']['sha256'] not in seen:
            selected.append(row);seen.add(row['rgb']['sha256'])
            if len(selected)==limit:break
    require(len(selected)==limit,'not enough unused reach episodes/images; never fill with used frames')
    return selected


def _parent(path):
    manifest=json.loads(Path(path).read_text(encoding='utf-8'));sources={}
    for panel,witness in manifest['source_witnesses'].items():
        rows,actual=audited_rows(witness['root'],witness['splits_path'])
        require(all(actual[k]==v for k,v in witness.items()),'parent source witness changed')
        sources[panel]={r['sample_id']:r for r in rows}
    for case in manifest['cases']:
        witness=manifest['source_witnesses'][case['panel']]
        row=sources[case['panel']][case['case_id'].split(':',1)[1]]
        require(case_from_row(row,case['panel'],witness['root'])==case,'parent case changed from source')
    return manifest,sources


def conditions(panel,history_len):
    prefix='history-' if panel=='history' else ''
    result=[]
    for sample in [True,False]:
        for mode in ['none','wasd-zero-v1']:
            name=('raw' if mode=='none' else 'grammar')+('-sample' if sample else '-greedy')
            row=dict(id=prefix+name,panel=panel,explicit=True,reasoning=False,history_len=history_len,
                     sample=sample,decoder=mode)
            if not sample:row['seeds']=[20261203]
            result.append(row)
    return result


def validate_selection(manifest):
    if 'selection_kind' not in manifest:return
    parents=[]
    for witness in manifest['selection_parents']:
        require(sha256_file(witness['path'])==witness['sha256'],'selection parent identity changed')
        parents.append(_parent(witness['path'])[0])
    require(len(parents)==2,'two prior cohorts required for exclusion/lineage')
    if manifest['selection_kind']=='known-controls-and-expert-history-v1':
        expected=[c for c in parents[0]['cases'] if c['panel']=='controls']+parents[1]['cases']
    else:
        require(manifest['selection_kind']=='unused-reach-in-source-order-v1','unknown selection rule')
        witness=manifest['source_witnesses']['controls']
        rows,_=audited_rows(witness['root'],witness['splits_path'])
        selected=select_fresh(rows,[c for p in parents for c in p['cases']],manifest['fresh_count'])
        expected=[case_from_row(r,'controls',witness['root']) for r in selected]
    require(manifest['cases']==expected,'cohort differs from frozen source-order selection')


def prepare(controls_manifest,controls_references,history_manifest,history_references,template,output,fresh_count=16):
    first,first_rows=_parent(controls_manifest);past,past_rows=_parent(history_manifest)
    require(sha256_file(template)==first['template_sha256']==past['template_sha256'],'template identity differs')
    first_refs=json.loads(Path(controls_references).read_text(encoding='utf-8'))
    past_refs=json.loads(Path(history_references).read_text(encoding='utf-8'))
    for manifest,rows,refs in [(first,first_rows,first_refs),(past,past_rows,past_refs)]:
        require(set(refs)=={c['case_id'] for c in manifest['cases']},'parent reference coverage mismatch')
        for case in manifest['cases']:
            require(refs[case['case_id']]['action']==rows[case['panel']][case['case_id'].split(':',1)[1]]['action'],
                    'parent reference changed from recorded action')
    parent_witnesses=[{'path':str(Path(p).resolve()),'sha256':sha256_file(p)} for p in [controls_manifest,history_manifest]]
    common={'schema_version':1,'seeds':[20261203,20261204,20261205,20261206],
            'template_sha256':sha256_file(template),'seed_policy':'per-case-sha256-v1',
            'sampling':{'top_k':50,'top_p':1.0,'temperature':1.0},'max_new_tokens':2048,
            'per_request_max_seconds':30,'stop_policy':'retain semantic failures; abort runtime errors; no automatic model retry',
            'selection_parents':parent_witnesses,'case_generator_sha256':sha256_file(__file__)}
    known=copy.deepcopy(common)
    known.update(cases=[c for c in first['cases'] if c['panel']=='controls']+past['cases'],
                 conditions=conditions('controls',0)+conditions('history',1),
                 source_witnesses={'controls':first['source_witnesses']['controls'],'history':past['source_witnesses']['history']},
                 selection_kind='known-controls-and-expert-history-v1')
    rows=list(first_rows['controls'].values())
    selected=select_fresh(rows,first['cases']+past['cases'],fresh_count)
    fresh=copy.deepcopy(common)
    fresh.update(cases=[case_from_row(r,'controls',first['source_witnesses']['controls']['root']) for r in selected],
                 conditions=conditions('controls',0),source_witnesses={'controls':first['source_witnesses']['controls']},
                 selection_kind='unused-reach-in-source-order-v1',fresh_count=fresh_count)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    for name,manifest in [('known',known),('fresh',fresh)]:
        manifest['comparison_pairs']=[(p+'raw-'+suffix,p+'grammar-'+suffix) for p in
                                      (['','history-'] if name=='known' else ['']) for suffix in ['sample','greedy']]
        validate_selection(manifest)
        refs={c['case_id']:(first_refs|past_refs)[c['case_id']] for c in manifest['cases']} if name=='known' else {
             c['case_id']:{'action':r['action'],'kind':'expert-action-agreement'} for c,r in zip(manifest['cases'],selected)}
        folder=output/name;folder.mkdir()
        (folder/'cases.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8',newline='\n')
        (folder/'references.json').write_text(json.dumps(refs,indent=2),encoding='utf-8',newline='\n')
    return known,fresh


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['controls-manifest','controls-references','history-manifest','history-references','template','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--fresh-count',type=int,default=16)
    args=p.parse_args();known,fresh=prepare(**vars(args))
    print(json.dumps({name:{'cases':len(m['cases']),'manifest_sha256':sha256_file(args.output/name/'cases.json')}
                      for name,m in [('known',known),('fresh',fresh)]}))


if __name__=='__main__':main()
