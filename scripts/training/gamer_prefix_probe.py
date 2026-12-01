"""Conditional next-key diagnostic with a forced prefix, NOT full action generation.

Reuses the retained first-key forward path without selecting/executing a template
action. No current labels are loaded. This is neither official Gamer inference
nor a replacement for the full-decoder baseline.
"""
import argparse
import json
import math
import sys
from pathlib import Path
import time

from scripts.training.action_head import FORCED_PREFIX, first_key_contract, forward_action_logits
from scripts.training.data import require, sha256_file
from scripts.training.gamer_cases import EXPLICIT, build_messages
from scripts.training.gamer_compare import digest_json
from scripts.training.gamer_probe import render_prompt
from scripts.training.gamer_tensors import tensor_fingerprints


def probabilities(values,normalizer):
    require(values and math.isfinite(normalizer) and all(math.isfinite(v) for v in values.values()),'finite logits required')
    require(normalizer>=max(values.values())-1e-6,'full-vocabulary normalizer is inconsistent')
    result={k:math.exp(v-normalizer) for k,v in values.items()}
    require(sum(result.values())<=1+1e-5,'selected token mass exceeds the full vocabulary')
    return result


def candidate_contract(tokenizer,tail):
    prefix,base=first_key_contract(tokenizer,tail)
    text=tokenizer.decode(tail,skip_special_tokens=False)+FORCED_PREFIX
    extended=tokenizer.encode(text,add_special_tokens=False)
    ids=dict(zip(['W','A','S','D','empty_first_group'],base))
    for key in ['Up','Down','Left','Right']:
        full=tokenizer.encode(text+' '+key,add_special_tokens=False)
        require(full[:-1]==extended,'arrow key must be one exact continuation token')
        ids[key]=full[-1]
    require(len(set(ids.values()))==len(ids),'ambiguous diagnostic key tokens')
    return prefix,ids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['model','manifest','template','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    from scripts.training.hf_backend import RGBBackend,environment,require_guard
    require_guard()
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    require(sha256_file(args.template)==manifest['template_sha256'],'template changed')
    cases=[c for c in manifest['cases'] if c['panel']=='controls']
    require(len(cases)==24,'use all 24 frozen control cases')
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter_ns();backend=RGBBackend(args.model)
    config={'manifest_sha256':sha256_file(args.manifest),'model':backend.identity,
            'python_executable':sys.executable,'python_prefix':sys.prefix,
            'environment':environment(),'forced_prefix':FORCED_PREFIX,'history_len':0,'reasoning':False,
            'source_sha256':{name:sha256_file(Path(__file__).parent/name) for name in
                             ['gamer_prefix_probe.py','action_head.py','gamer_cases.py','gamer_compare.py',
                              'gamer_probe.py','gamer_randomization.py','gamer_tensors.py','hf_backend.py','formatting.py','data.py']},
            'load_ms':(time.perf_counter_ns()-started)/1e6,
            'scope':'conditional token logits given forced zero mouse/action prefix; no complete actions generated or executed'}
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    template=args.template.read_text(encoding='utf-8')
    from PIL import Image
    torch=backend.torch
    original_model=backend.model
    captured={}
    def capture_forward(**kwargs):
        # The retained helper appends the forced prefix and extends masks.
        # Capture its ACTUAL forward inputs, not just the unextended batch.
        captured['inputs']=tensor_fingerprints({k:v for k,v in kwargs.items() if isinstance(v,torch.Tensor)})
        return original_model(**kwargs)
    backend.model=capture_forward
    with (args.output/'results.jsonl').open('x',encoding='utf-8') as log:
        for index,case in enumerate(cases):
            for explicit in ([False,True] if index%2==0 else [True,False]):
                prompt=render_prompt(template,case['game'],case['rules']+(EXPLICIT if explicit else ''),case['bindings'])
                messages,paths=build_messages(case,prompt,reasoning=False)
                require(sha256_file(paths[0])==case['rgb']['sha256'],'image changed')
                with Image.open(paths[0]) as im:image=im.convert('RGB')
                rendered=backend.processor.apply_chat_template(messages,tokenize=False,continue_final_message=True,add_generation_prompt=False)
                batch=backend.processor(text=[rendered],images=[image],return_tensors='pt').to(backend.device)
                prefix,ids=candidate_contract(backend.processor.tokenizer,batch['input_ids'][0,-64:].tolist())
                torch.cuda.reset_peak_memory_stats()
                backend.synchronize();begin=time.perf_counter_ns()
                with torch.inference_mode():
                    logits,base_ids=forward_action_logits(backend,batch)
                    require(base_ids==list(ids.values())[:5],'shared forward candidate identity changed')
                    values={k:float(logits[v]) for k,v in ids.items()}
                    normalizer=float(torch.logsumexp(logits.float(),dim=-1))
                    top=logits.float().topk(20)
                backend.synchronize();end=time.perf_counter_ns()
                row={'case_id':case['case_id'],'condition':'explicit-prefix' if explicit else 'stock-prefix',
                     'messages_sha256':digest_json(messages),'image_sha256':case['rgb']['sha256'],
                     'input_ids_sha256':digest_json(batch['input_ids'][0].tolist()),'forced_prefix_ids':prefix,
                     'candidate_ids':ids,'raw_logits':values,'full_vocabulary_logsumexp':normalizer,
                     'actual_forward_input_tensor_fingerprints':captured['inputs'],
                     'absolute_next_token_probabilities':probabilities(values,normalizer),
                     'top20':[{'id':int(i),'token':backend.processor.tokenizer.decode([int(i)],skip_special_tokens=False),'logit':float(v)}
                              for i,v in zip(top.indices.tolist(),top.values.tolist())],
                     'forward_ms':(end-begin)/1e6,
                     'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                     'peak_cuda_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,
                     'execution':'none','generated_action':None}
                log.write(json.dumps(row)+'\n');log.flush()
                print(json.dumps({'case_id':row['case_id'],'condition':row['condition'],
                                   'top_token':row['top20'][0]['token']}),flush=True)
    (args.output/'complete.json').write_text(json.dumps({'requests':len(cases)*2,
                          'results_sha256':sha256_file(args.output/'results.jsonl')}),encoding='utf-8')
    backend.model=original_model


if __name__=='__main__':main()
