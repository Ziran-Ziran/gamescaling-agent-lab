"""CPU-only reconstruction of frozen inputs, actual history and saved-model outputs."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from scripts.training.data import require, sha256_file
from scripts.training.gamer_cases import EXPLICIT, audited_rows, build_messages, case_from_row
from scripts.training.gamer_compare import assess, digest_json, planned_requests
from scripts.training.gamer_probe import render_prompt
from scripts.training.metrics import action_signature
from scripts.training.gamer_randomization import request_seed
from scripts.training.gamer_tensors import tensor_fingerprints
from scripts.training.gamer_constraints import TokenGrammar,validate_decoder_condition


def validate_encoded_input(row,rendered,ids,grids,sizes,tensor_hashes=None):
    require(row['rendered_sha256']==hashlib.sha256(rendered.encode()).hexdigest(),'chat template rendering mismatch')
    require(row['input_ids_sha256']==digest_json(ids) and row['input_tokens']==len(ids),'encoded input token identity mismatch')
    require(row['image_grid_thw']==grids and row['image_sizes']==sizes,'encoded visual input identity mismatch')
    if 'input_tensor_fingerprints' in row:
        require(tensor_hashes is not None and row['input_tensor_fingerprints']==tensor_hashes,
                'actual model-input tensor fingerprint mismatch')


def validate_decoder_record(row,condition,vocabulary):
    mode=condition.get('decoder','none')
    require(row.get('decoder','none')==mode,'saved decoder differs from frozen condition')
    if mode=='none':
        require(row.get('constraint') is None,'unconstrained request contains a forged constraint record')
        return
    require(vocabulary is not None and row.get('constraint') is not None,'constraint vocabulary/trace missing')
    record=row['constraint']
    require(record['mode']==mode,'constraint record mode mismatch')
    actual=vocabulary.validate_ids(row['generated_ids'],record['trace'],require_complete=False)
    require(all(record[k]==v for k,v in actual.items()),'constraint completion metadata mismatch')
    require(row['action_complete']==record['complete'],'action/grammar completion mismatch')
    require(abs(record['processor_ms']-sum(r['processor_ms'] for r in record['trace']))<1e-6,
            'constraint timing aggregate mismatch')


def verify_rows(manifest, rows, references, constraint_vocabulary=None):
    cases = {c['case_id']: c for c in manifest['cases']}
    conditions = {c['id']: c for c in manifest['conditions']}
    expected = {(case['case_id'], condition['id'], seed)
                for seed in manifest['seeds'] for panel in {c['panel'] for c in manifest['cases']}
                for case, condition, seed in planned_requests(manifest, panel, seed)}
    keys = [(r['case_id'], r['condition'], r['seed']) for r in rows]
    require(len(keys) == len(set(keys)) and set(keys) == expected, 'missing, duplicate or unplanned requests')
    require(set(references) == set(cases), 'reference case set mismatch')
    groups, strata, seeds, failures, replayed = defaultdict(list), defaultdict(list), defaultdict(list), [], {}
    for row in rows:
        case, condition = cases[row['case_id']], conditions[row['condition']]
        validate_decoder_condition(condition,case)
        validate_decoder_record(row,condition,constraint_vocabulary)
        require(row.get('runtime_error') is None, 'runtime failure prevents a complete audit')
        actual_seed=request_seed(row['seed'],case['case_id'],manifest.get('seed_policy','shared-v1'))
        if manifest.get('seed_policy') or 'request_seed' in row:
            require(row.get('request_seed')==actual_seed,'request RNG seed differs from frozen policy')
        score = assess(row['full_text'], case)
        require(all(row.get(k) == v for k, v in score.items()), 'saved score differs from raw output')
        require(row['history_count'] == min(condition['history_len'], len(case['history'])), 'history count mismatch')
        start, encoded, end = (row[k] for k in ('start_ns', 'encoded_ns', 'end_ns'))
        require(all(type(v) is int for v in (start, encoded, end)) and 0 <= start <= encoded <= end, 'invalid monotonic timing')
        for key, value in [('encode_ms', (encoded-start)/1e6), ('inference_ms', (end-encoded)/1e6), ('total_ms', (end-start)/1e6)]:
            require(math.isfinite(row[key]) and abs(row[key]-value) < 1e-6, 'timing aggregate mismatch')
        reference = references[case['case_id']]
        score['reference_match'] = score['strict_valid'] and action_signature(score['action']) == action_signature(reference['action'])
        score['last_actual_action_match']=bool(row['history_count'] and score['strict_valid'] and
             action_signature(score['action'])==action_signature(case['history'][-1]['action']))
        score.update(total_ms=row['total_ms'], input_tokens=row.get('input_tokens'),
                     allocated=row['peak_cuda_allocated_mib'], reserved=row['peak_cuda_reserved_mib'],
                     cap_reached=row.get('cap_reached', False),history_count=row['history_count'],
                     constraint_ms=(row.get('constraint') or {}).get('processor_ms',0),
                     constraint_complete=(row.get('constraint') or {}).get('complete',False),
                     constrained=condition.get('decoder','none')!='none')
        groups[condition['id']].append(score)
        strata[condition['id'] + ':' + case['task']].append(score)
        seeds[condition['id'] + ':' + str(row['seed'])].append(score)
        replayed[(row['case_id'], row['seed'], condition['id'])] = score
        if not score['control_valid']:
            failures.append(dict(case_id=row['case_id'], seed=row['seed'], condition=condition['id'], rejection=score['rejection']))
    def summary(values):
        times = sorted(v['total_ms'] for v in values)
        result={'requests': len(values), **{k: sum(bool(v[k]) for v in values)
                for k in ['strict_valid', 'control_valid', 'noop', 'reference_match', 'cap_reached']},
                'total_ms_p50': statistics.median(times),
                'total_ms_p95': times[math.ceil(.95*len(times))-1],
                'max_allocated_mib': max(v['allocated'] for v in values),
                'max_reserved_mib': max(v['reserved'] for v in values)}
        if any(v['history_count'] for v in values):
            result['last_actual_action_match']=sum(v['last_actual_action_match'] for v in values)
        if any(v['constrained'] for v in values):
            result.update(constraint_requests=sum(v['constrained'] for v in values),
                          constraint_complete=sum(v['constraint_complete'] for v in values),
                          constraint_ms_p50=statistics.median(v['constraint_ms'] for v in values))
        return result
    pairs = {}
    comparisons=manifest.get('comparison_pairs',[('stock','explicit'), ('explicit','greedy'), ('explicit','nothink'),
                        ('history0','history1'), ('history1','history3'), ('history3','history3-nothink')])
    if 'comparison_pairs' in manifest:
        require(all(isinstance(pair,(list,tuple)) and len(pair)==2 and all(c in conditions for c in pair) and pair[0]!=pair[1]
                    and conditions[pair[0]]['panel']==conditions[pair[1]]['panel'] for pair in comparisons),
                'invalid frozen comparison pair')
        require(len({tuple(pair) for pair in comparisons})==len(comparisons),'duplicate frozen comparison pair')
    for left, right in comparisons:
        if left not in groups or right not in groups: continue
        items = [(value, replayed[(cid, seed, right)]) for (cid, seed, cond), value in replayed.items()
                 if cond == left and (cid,seed,right) in replayed]
        pairs[left + '->' + right] = {'pairs': len(items), **{
            key: {'gain': sum(not a[key] and b[key] for a,b in items),
                  'loss': sum(a[key] and not b[key] for a,b in items)}
            for key in ['control_valid','noop','reference_match']}}
    return {'requests': len(rows), 'unique_cases': len(cases),
            'groups': {k: summary(v) for k,v in groups.items()},
            'by_task': {k: summary(v) for k,v in strata.items()},
            'by_seed': {k: summary(v) for k,v in seeds.items()}, 'paired': pairs, 'failures': failures,
            'scope': 'finite saved-frame comparisons; seed repetitions are not independent tasks; no gameplay success',
            'p95': 'nearest rank within recorded requests; not an online latency guarantee'}


def audit_files(manifest_path, references_path, template_path, model_path, run_paths, source_root, expected_sha, verify_input_tensors=False):
    require(sha256_file(manifest_path) == expected_sha, 'frozen manifest identity mismatch')
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    from scripts.training.gamer_constraint_cases import validate_selection
    validate_selection(manifest)
    references = json.loads(Path(references_path).read_text(encoding='utf-8'))
    require(sha256_file(template_path) == manifest['template_sha256'], 'template changed')
    template = Path(template_path).read_text(encoding='utf-8')
    source_rows = {}
    for panel, witness in manifest['source_witnesses'].items():
        rows, actual = audited_rows(witness['root'], witness['splits_path'])
        require(all(actual[k] == v for k,v in witness.items()), 'source witness changed')
        source_rows[panel] = {r['sample_id']: r for r in rows}
    for case in manifest['cases']:
        witness = manifest['source_witnesses'][case['panel']]
        row = source_rows[case['panel']][case['case_id'].split(':',1)[1]]
        require(case_from_row(row, case['panel'], witness['root']) == case, 'case differs from re-audited source observation/history')
        require(references[case['case_id']]['action'] == row['action'], 'reference differs from separate recorded action')
    # Tokenizers performs text decoding only; never imports torch or initializes CUDA.
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(Path(model_path) / 'tokenizer.json'))
    from scripts.training.hf_backend import model_identity
    identity = model_identity(model_path)
    processor, input_cache = None, {}
    if verify_input_tensors:
        import torch
        from transformers import AutoProcessor
        torch.set_num_threads(1)
        processor=AutoProcessor.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    constraint_vocabulary=None
    if any(c.get('decoder','none')!='none' for c in manifest['conditions']):
        require(processor is not None,'constrained run audit requires --verify-input-tensors')
        constraint_vocabulary=TokenGrammar.from_tokenizer(processor.tokenizer)
    all_rows, evidence, seen_runs = [], [], set()
    for path in map(Path, run_paths):
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        run_key = (config['panel'], config['seed'])
        require(run_key not in seen_runs, 'duplicate run')
        seen_runs.add(run_key)
        require(config['manifest_sha256'] == expected_sha and config['manifest'] == manifest, 'run input manifest changed')
        require(config['model'] == identity, 'model identity changed')
        if constraint_vocabulary is not None:
            require(config['constraint_vocabulary']['fingerprint']==constraint_vocabulary.fingerprint,
                    'constraint vocabulary identity changed')
        for name, digest in config['source_sha256'].items():
            require(sha256_file(Path(source_root) / name) == digest, 'executed source snapshot changed')
        marker = json.loads((path / 'complete.json').read_text(encoding='utf-8'))
        require(marker['results_sha256'] == sha256_file(path / 'results.jsonl'), 'results changed after completion')
        rows = [json.loads(line) for line in (path / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
        plan = list(planned_requests(manifest, *run_key))
        require([(r['case_id'],r['condition'],r['seed']) for r in rows] ==
                [(c['case_id'],d['id'],s) for c,d,s in plan], 'run order/coverage differs from frozen schedule')
        require(marker['requests'] == len(rows) == config['planned_requests'], 'run count mismatch')
        last_end = -1
        for row, (case, condition, _) in zip(rows, plan):
            prompt = render_prompt(template,case['game'],case['rules']+(EXPLICIT if condition['explicit'] else ''),case['bindings'])
            messages, paths = build_messages(case,prompt,history_len=condition['history_len'],reasoning=condition['reasoning'])
            require(row['messages_sha256'] == digest_json(messages), 'rendered message source mismatch')
            require(row['image_sha256'] == [sha256_file(p) for p in paths], 'input image provenance mismatch')
            require(len(row['image_grid_thw']) == len(paths), 'image/history grid mismatch')
            require(row['completion'] == tokenizer.decode(row['generated_ids'],skip_special_tokens=False), 'raw token decode mismatch')
            require(row['generated_tokens'] == len(row['generated_ids']), 'token count mismatch')
            require(row['full_text'] == messages[-1]['content'] + row['completion'], 'completion/prefill mismatch')
            if processor is not None:
                from PIL import Image
                key=(row['messages_sha256'],tuple(row['image_sha256']))
                if key not in input_cache:
                    images=[]
                    for image_path in paths:
                        with Image.open(image_path) as image:images.append(image.convert('RGB'))
                    rendered=processor.apply_chat_template(messages,tokenize=False,
                            continue_final_message=True,add_generation_prompt=False)
                    batch=processor(text=[rendered],images=images,return_tensors='pt')
                    input_cache[key]=(rendered,batch['input_ids'][0].tolist(),
                                      batch['image_grid_thw'].tolist(),[list(i.size) for i in images],tensor_fingerprints(batch))
                validate_encoded_input(row,*input_cache[key])
            require(row['execution'] == 'none' and row['precision'] == 'BF16', 'unexpected execution/precision')
            require(row['start_ns'] >= last_end, 'request times overlap or go backwards')
            last_end = row['end_ns']
        all_rows.extend(rows)
        evidence.append({'run':path.name,'config_sha256':sha256_file(path/'config.json'),
                         'results_sha256':sha256_file(path/'results.jsonl'),'load_ms':config['load_ms']})
    report = verify_rows(manifest,all_rows,references,constraint_vocabulary)
    report.update(manifest_sha256=expected_sha, references_sha256=sha256_file(references_path),
                  evidence=evidence, model_fingerprint=identity['fingerprint'],
                  token_grid_reconstruction=verify_input_tensors,unique_encoded_inputs=len(input_cache),
                  full_tensor_fingerprints_verified_requests=sum('input_tensor_fingerprints' in row for row in all_rows) if verify_input_tensors else 0,
                  reconstruction_scope='legacy rows: text/input_ids/grid/original image size only; rows with fingerprints: all declared pre-transfer tensor dtype/shape/content')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifest','references','template','model','source-root','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expect-manifest-sha256',required=True)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--verify-input-tensors',action='store_true')
    args=p.parse_args()
    report=audit_files(args.manifest,args.references,args.template,args.model,args.runs,args.source_root,args.expect_manifest_sha256,args.verify_input_tensors)
    require(not args.output.exists(),'audit output must be new')
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'requests':report['requests'],'groups':report['groups'],'paired':report['paired']},indent=2))


if __name__=='__main__': main()
