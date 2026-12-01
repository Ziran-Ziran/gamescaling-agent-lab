"""Bounded, local-only Gamer prompt probe. No game or input execution.

The caller supplies the pinned upstream template and a source-audited frame
manifest. Results are plumbing evidence, never task-success measurements.
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from scripts.training.data import require, sha256_file, strict_action


def render_prompt(template, game, rules, bindings):
    values = {'GAME_NAME': game, 'GAME_RULES': rules, 'KEY_BINDINGS': bindings}
    for name in values:
        require('{' + name + '}' in template, 'missing template placeholder ' + name)
    return re.sub(r'\{(GAME_NAME|GAME_RULES|KEY_BINDINGS)\}',
                  lambda m: values[m[1]], template)


def extract_action(full_text):
    match = re.fullmatch(r'<think>(?:(?!</?think>|<\|action_).)*</think>\s*(<\|action_start\|>.*?<\|action_end\|>)\s*',
                         full_text, flags=re.S)
    require(match is not None, 'expected closed reasoning followed by one complete action')
    return strict_action(match[1])


def delimiter_ids(tokenizer, tag):
    ids = tokenizer.encode(tag, add_special_tokens=False)
    require(ids and tokenizer.decode(ids, skip_special_tokens=False) == tag,
            'action delimiter must roundtrip without adding or dropping text')
    return ids


def validate_controls(action, allowed_keys, mouse_allowed):
    strict_action(action)
    parts = action.removeprefix('<|action_start|>').removesuffix('<|action_end|>').split(';')
    require(all(set(group.split()) <= set(allowed_keys) for group in parts[1:]),
            'action contains a key not bound in this task')
    require(mouse_allowed or all(int(n) == 0 for n in parts[0].split()),
            'task forbids mouse movement and scroll')


def messages(prompt, *, reasoning=True):
    return [{'role': 'system', 'content': prompt},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'current game screen'},
                                          {'type': 'image'}]},
            {'role': 'assistant', 'content': '<think>' if reasoning else '<think>\n\n</think>'}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-new-tokens', type=int, default=2048, choices=range(1, 2049))
    parser.add_argument('--seed', type=int, default=20261201)
    args = parser.parse_args()
    from scripts.training.hf_backend import RGBBackend, environment, require_guard
    require_guard()
    spec = json.loads(args.manifest.read_text(encoding='utf-8'))
    require(spec['schema_version'] == 1 and len(spec['frames']) >= 3, 'three source-audited frames required')
    template = args.template.read_text(encoding='utf-8')
    require(sha256_file(args.template) == spec['template_sha256'], 'template changed')
    # Validate every input before importing/loading the model.
    for frame in spec['frames']:
        require(sha256_file(frame['image']) == frame['image_sha256'], 'image changed')
        require(bool(frame['source']), 'frame provenance required')
        require(isinstance(frame['allowed_keys'], list) and frame['allowed_keys'] and
                all(isinstance(key, str) for key in frame['allowed_keys']), 'task key allowlist required')
        require(type(frame['mouse_allowed']) is bool, 'explicit mouse permission required')
        render_prompt(template, frame['game'], frame['rules'], frame['bindings'])
    args.output.mkdir(parents=True, exist_ok=False)
    config = {'arguments': vars(args) | {'model': str(args.model), 'template': str(args.template),
                                         'manifest': str(args.manifest), 'output': str(args.output)},
              'manifest': spec, 'manifest_sha256': sha256_file(args.manifest),
              'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'source_sha256': sha256_file(__file__),
              'reasoning': True, 'temperature': 1.0, 'history': [],
              'image_transport': 'decoded original RGB; no JPEG re-encode; checkpoint processor resizing',
              'execution': 'none; proposed actions never committed', 'precision': 'BF16',
              'attention': 'sdpa', 'engine': 'Transformers; not Streaming-vLLM'}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    started = time.perf_counter()
    backend = RGBBackend(args.model, learning_seed=args.seed)
    load_ms = (time.perf_counter() - started) * 1000
    torch = backend.torch
    config.update(model=backend.identity, environment=environment(), load_ms=load_ms,
                  generation_config=backend.model.generation_config.to_dict())
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    tokens = {}
    for tag in ('<|action_start|>', '<|action_end|>'):
        tokens[tag] = delimiter_ids(backend.processor.tokenizer, tag)
    config['action_tokens'] = tokens
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    from PIL import Image
    with (args.output / 'results.jsonl').open('x', encoding='utf-8') as log:
        for frame in spec['frames']:
            row = {'id': frame['id'], 'image_sha256': frame['image_sha256'], 'error': None}
            try:
                prompt = render_prompt(template, frame['game'], frame['rules'], frame['bindings'])
                with Image.open(frame['image']) as source:
                    image = source.convert('RGB')
                row.update(image_size=list(image.size), system_prompt=prompt)
                torch.cuda.reset_peak_memory_stats()
                torch.manual_seed(args.seed)
                backend.synchronize()
                begin = time.perf_counter()
                rendered = backend.processor.apply_chat_template(messages(prompt), tokenize=False,
                            continue_final_message=True, add_generation_prompt=False)
                batch = backend.processor(text=[rendered], images=[image], return_tensors='pt').to(backend.device)
                backend.synchronize()
                encoded = time.perf_counter()
                with torch.inference_mode():
                    out = backend.model.generate(**batch, do_sample=True, temperature=1.0,
                        max_new_tokens=args.max_new_tokens, use_cache=True,
                        stop_strings=['<|action_end|>'], tokenizer=backend.processor.tokenizer,
                        pad_token_id=backend.processor.tokenizer.pad_token_id)
                backend.synchronize()
                ended = time.perf_counter()
                ids = out[0, batch['input_ids'].shape[-1]:]
                raw = backend.processor.tokenizer.decode(ids, skip_special_tokens=False)
                full = '<think>' + raw
                row.update(completion=raw, full_text=full, generated_tokens=len(ids),
                    input_tokens=batch['input_ids'].shape[-1],
                    pixel_values_shape=list(batch['pixel_values'].shape),
                    image_grid_thw=batch['image_grid_thw'].tolist(),
                    cap_reached=len(ids) >= args.max_new_tokens,
                    encode_ms=(encoded-begin)*1000, inference_ms=(ended-encoded)*1000,
                    total_ms=(ended-begin)*1000,
                    peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                    peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/1024**2)
                row['action'] = extract_action(full)
                row['strict_valid'] = True
                validate_controls(row['action'], frame['allowed_keys'], frame['mouse_allowed'])
                row['control_valid'] = True
            except Exception as exc:
                row.update(error=f'{type(exc).__name__}: {exc}', control_valid=False)
                row.setdefault('strict_valid', False)
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps({k: row.get(k) for k in ('id', 'strict_valid', 'error', 'total_ms')}), flush=True)
            if row['error']:
                raise SystemExit(1)  # Keep the failure; no automatic retry or approximation.


if __name__ == '__main__':
    main()
