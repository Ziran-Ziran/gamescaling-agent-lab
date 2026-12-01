"""Frozen, exhaustive saved-frame comparison. No labels, training or input execution."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from scripts.training.data import require, sha256_file
from scripts.training.gamer_cases import EXPLICIT, build_messages, validate_case
from scripts.training.gamer_probe import delimiter_ids, extract_action, render_prompt, validate_controls
from scripts.training.gamer_randomization import request_seed
from scripts.training.gamer_tensors import tensor_fingerprints
from scripts.training.gamer_constraints import TokenGrammar,WASDLogitsProcessor,validate_decoder_condition


def action_complete(text):
    return text.startswith('<think>') and '</think>' in text and '<|action_end|>' in text.partition('</think>')[2]


def assess(text, case):
    result = {'strict_valid': False, 'control_valid': False, 'noop': False, 'action': None, 'rejection': None}
    try:
        action = extract_action(text)
        result.update(strict_valid=True, action=action)
        parts = action.removeprefix('<|action_start|>').removesuffix('<|action_end|>').split(';')
        result['noop'] = all(int(x) == 0 for x in parts[0].split()) and not any(g.split() for g in parts[1:])
        validate_controls(action, case['allowed_keys'], case['mouse_allowed'])
        result['control_valid'] = True
    except ValueError as exc:
        result['rejection'] = str(exc)
    return result


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def planned_requests(manifest, panel, seed):
    conditions = [c for c in manifest['conditions'] if c['panel'] == panel and seed in c.get('seeds',manifest['seeds'])]
    if not conditions:return
    for index, case in enumerate(c for c in manifest['cases'] if c['panel'] == panel):
        # Rotate order; no condition can be systematically cold or first.
        order = conditions[index % len(conditions):] + conditions[:index % len(conditions)]
        for condition in order:
            yield case, condition, seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--template', type=Path, required=True)
    p.add_argument('--panel', choices=['controls', 'history'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from scripts.training.hf_backend import RGBBackend, environment, require_guard
    require_guard()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    require(args.seed in manifest['seeds'], 'seed was not frozen')
    require(sha256_file(args.template) == manifest['template_sha256'], 'template changed')
    template = args.template.read_text(encoding='utf-8')
    jobs = list(planned_requests(manifest, args.panel, args.seed))
    require(jobs, 'empty comparison')
    for case, condition, _ in jobs:
        validate_case(case)
        validate_decoder_condition(condition,case)
        for rgb in [case['rgb'], *[h['rgb'] for h in case['history']]]:
            require(sha256_file(rgb['path']) == rgb['sha256'], 'input image changed')
    args.output.mkdir(parents=True, exist_ok=False)
    source_names = ['gamer_compare.py', 'gamer_cases.py', 'gamer_probe.py', 'gamer_randomization.py', 'gamer_tensors.py', 'hf_backend.py', 'formatting.py', 'data.py', 'gamer_constraints.py', 'gamer_constraint_cases.py']
    config = {'manifest_sha256': sha256_file(args.manifest), 'manifest': manifest,
              'source_sha256': {name: sha256_file(Path(__file__).parent / name) for name in source_names},
              'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'python_executable':sys.executable,'python_prefix':sys.prefix,
              'panel': args.panel, 'seed': args.seed, 'planned_requests': len(jobs),
              'execution': 'none', 'history': 'recorded completed actual actions only',
              'image_transport': 'native decoded RGB; no JPEG re-encode; checkpoint processor',
              'stop': 'first action_end after closed think; ignore quoted end inside open reasoning'}
    def write_config():
        (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    write_config()
    load_start = time.perf_counter_ns()
    backend = RGBBackend(args.model, learning_seed=args.seed)
    config.update(model=backend.identity, environment=environment(),
                  load_ms=(time.perf_counter_ns() - load_start)/1e6,
                  action_tokens={tag: delimiter_ids(backend.processor.tokenizer, tag)
                                 for tag in ['<|action_start|>', '<|action_end|>']},
                  generation_config=backend.model.generation_config.to_dict())
    write_config()
    vocabulary=None
    if any(c.get('decoder','none')=='wasd-zero-v1' for _,c,_ in jobs):
        compile_start=time.perf_counter_ns()
        vocabulary=TokenGrammar.from_tokenizer(backend.processor.tokenizer)
        config['constraint_vocabulary']={'fingerprint':vocabulary.fingerprint,'candidate_pieces':len(vocabulary.pieces),
              'eos_token_id':vocabulary.eos_token_id,'excluded_ids':vocabulary.excluded_ids,
              'build_ms':(time.perf_counter_ns()-compile_start)/1e6,
              'order':'custom mask before temperature/top_k/top_p in pinned Transformers 5.14.1'}
        write_config()
    torch = backend.torch
    from PIL import Image
    from transformers import StoppingCriteria, StoppingCriteriaList,LogitsProcessorList
    class EndAfterThink(StoppingCriteria):
        def __init__(self, length, prefill): self.length, self.prefill = length, prefill
        def __call__(self, input_ids, scores, **kwargs):
            text = self.prefill + backend.processor.tokenizer.decode(input_ids[0, self.length:], skip_special_tokens=False)
            return torch.tensor([action_complete(text)], device=input_ids.device)
    with (args.output / 'results.jsonl').open('x', encoding='utf-8') as log:
        for case, condition, seed in jobs:
            rules = case['rules'] + (EXPLICIT if condition['explicit'] else '')
            prompt = render_prompt(template, case['game'], rules, case['bindings'])
            messages, paths = build_messages(case, prompt, history_len=condition['history_len'], reasoning=condition['reasoning'])
            images = []
            for path in paths:
                with Image.open(path) as source: images.append(source.convert('RGB'))
            row = {'case_id': case['case_id'], 'condition': condition['id'], 'seed': seed,
                   'messages_sha256': digest_json(messages), 'history_count': len(images)-1,
                   'image_sha256': [sha256_file(path) for path in paths],
                   'runtime_error': None, 'precision': 'BF16', 'execution': 'none',
                   'decoder':condition.get('decoder','none')}
            row['request_seed']=request_seed(seed,case['case_id'],manifest.get('seed_policy','shared-v1'))
            torch.manual_seed(row['request_seed'])
            torch.cuda.reset_peak_memory_stats()
            backend.synchronize()
            start_ns = time.perf_counter_ns()
            processor=None;ids=[]
            try:
                rendered = backend.processor.apply_chat_template(messages, tokenize=False,
                                continue_final_message=True, add_generation_prompt=False)
                batch = backend.processor(text=[rendered], images=images, return_tensors='pt')
                fingerprint_start=time.perf_counter_ns()
                row['input_tensor_fingerprints']=tensor_fingerprints(batch)
                row['fingerprint_ms']=(time.perf_counter_ns()-fingerprint_start)/1e6
                batch=batch.to(backend.device)
                backend.synchronize()
                encoded_ns = time.perf_counter_ns()
                length = batch['input_ids'].shape[-1]
                prefill = messages[-1]['content']
                kwargs = {'do_sample': condition['sample'], 'max_new_tokens': manifest['max_new_tokens'],
                          'max_time': manifest['per_request_max_seconds'], 'use_cache': True,
                          'stopping_criteria': StoppingCriteriaList([EndAfterThink(length, prefill)]),
                          'pad_token_id': backend.processor.tokenizer.pad_token_id}
                if condition['sample']: kwargs.update(manifest['sampling'])
                if row['decoder']=='wasd-zero-v1':
                    processor=WASDLogitsProcessor(vocabulary,length)
                    kwargs['logits_processor']=LogitsProcessorList([processor])
                with torch.inference_mode(): out = backend.model.generate(**batch, **kwargs)
                backend.synchronize()
                end_ns = time.perf_counter_ns()
                ids = out[0, length:].tolist()
                raw = backend.processor.tokenizer.decode(ids, skip_special_tokens=False)
                text = prefill + raw
                if processor is not None:row['constraint']=processor.finish(ids)
                row.update(assess(text, case))
                row.update(completion=raw, full_text=text, generated_ids=ids, generated_tokens=len(ids),
                    input_tokens=length, input_ids_sha256=digest_json(batch['input_ids'][0].tolist()),
                    rendered_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                    image_grid_thw=batch['image_grid_thw'].tolist(), image_sizes=[list(i.size) for i in images],
                    start_ns=start_ns, encoded_ns=encoded_ns, end_ns=end_ns,
                    encode_ms=(encoded_ns-start_ns)/1e6, inference_ms=(end_ns-encoded_ns)/1e6,
                    total_ms=(end_ns-start_ns)/1e6, cap_reached=len(ids)>=manifest['max_new_tokens'],
                    action_complete=action_complete(text),
                    peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                    peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/1024**2)
                row['postprocess_ms']=(time.perf_counter_ns()-end_ns)/1e6
            except Exception as exc:
                row['runtime_error'] = f'{type(exc).__name__}: {exc}'
                if processor is not None:
                    row['partial_generated_ids']=ids or processor.observed_ids
                    row['partial_completion']=backend.processor.tokenizer.decode(row['partial_generated_ids'],skip_special_tokens=False)
                    row['partial_constraint_trace']=processor.trace
            log.write(json.dumps(row) + '\n'); log.flush()
            print(json.dumps({k: row.get(k) for k in ['case_id', 'condition', 'strict_valid', 'control_valid', 'noop', 'total_ms', 'runtime_error']}), flush=True)
            if row['runtime_error']: raise SystemExit(1)
    (args.output / 'complete.json').write_text(json.dumps({'requests': len(jobs),
                'results_sha256': sha256_file(args.output / 'results.jsonl')}), encoding='utf-8')


if __name__ == '__main__': main()
