"""CPU-only, target-free saved-frame cases and causal message construction."""
import argparse
import json
from pathlib import Path

from scripts.training.data import audit_episodes, read_jsonl, require, sha256_file, strict_action

RULES = ('Control the blue circular avatar on the visible grid and reach the green goal. '
         'Dark cells are walls; red cells are lethal hazards. A purple door requires collecting '
         'the yellow key first. The top-left indicator is yellow when a key is held. '
         'Each 200ms six-step all-held WASD action moves one cell. Mouse movement and '
         'scroll must be zero. The environment pauses during inference.')
BINDINGS = '- W -> move up\n- A -> move left\n- S -> move down\n- D -> move right'
EXPLICIT = (' Only the four keys W A S D are bound in this task. Up Down Left Right '
            'and every other key are unbound. Each group must be empty or contain only '
            'W A S D. The first three numbers must be exactly 0 0 0. Do not move the '
            'mouse, scroll, or press mouse buttons.')


def case_from_row(row, panel, root):
    def rgb(value):
        return {'path': str((Path(root) / value['path']).resolve()), 'sha256': value['sha256']}
    case = {k: row[k] for k in ('episode_id', 'frame_id', 'captured_ns', 'task', 'clock')}
    case.update(case_id=panel + ':' + row['sample_id'], panel=panel, game=row['game_id'],
                source={k: row['source'][k] for k in ('id', 'kind', 'license')},
                rgb=rgb(row['rgb']), rules=RULES, bindings=BINDINGS,
                allowed_keys=['W', 'A', 'S', 'D'], mouse_allowed=False,
                history=[dict(rgb=rgb(h['rgb']), action=h['action'], frame_id=h['frame_id'],
                              captured_ns=h['captured_ns'], action_end_ns=h['action_end_ns'])
                         for h in row['history']])
    validate_case(case)
    return case


def validate_case(case):
    fields = {'case_id', 'panel', 'game', 'source', 'rgb', 'rules', 'bindings', 'allowed_keys',
              'mouse_allowed', 'episode_id', 'frame_id', 'captured_ns', 'task', 'clock', 'history'}
    require(set(case) == fields, 'case contains missing or forbidden fields; targets are not inputs')
    require(set(case['rgb']) == {'path', 'sha256'}, 'RGB fields must be target-free')
    require(set(case['source']) == {'id', 'kind', 'license'}, 'unexpected source fields')
    require(case['clock'].get('kind') == 'monotonic' and case['clock'].get('unit') == 'ns', 'causal clock required')
    require(type(case['frame_id']) is int and type(case['captured_ns']) is int, 'integer frame time required')
    require(type(case['mouse_allowed']) is bool and isinstance(case['allowed_keys'], list), 'control permission required')
    previous_id, previous_capture, previous_end = -1, -1, -1
    require(isinstance(case['history'], list) and len(case['history']) <= 5, 'at most five past turns')
    for past in case['history']:
        require(set(past) == {'rgb', 'action', 'frame_id', 'captured_ns', 'action_end_ns'}, 'unexpected history fields')
        require(set(past['rgb']) == {'path', 'sha256'}, 'unexpected past RGB fields')
        fid, cap, end = past['frame_id'], past['captured_ns'], past['action_end_ns']
        require(all(type(v) is int for v in (fid, cap, end)), 'integer history time required')
        require(previous_id < fid < case['frame_id'] and previous_capture < cap,
                'history must precede the current frame in order')
        require(previous_end <= cap <= end <= case['captured_ns'], 'history execution crosses an observation boundary')
        strict_action(past['action'])
        previous_id, previous_capture, previous_end = fid, cap, end
    return case


def build_messages(case, prompt, *, history_len=0, reasoning=True):
    validate_case(case)
    require(type(history_len) is int and 0 <= history_len <= 5, 'history length must be 0..5')
    result, paths = [{'role': 'system', 'content': prompt}], []
    def user(rgb):
        paths.append(rgb['path'])
        result.append({'role': 'user', 'content': [{'type': 'text', 'text': 'current game screen'}, {'type': 'image'}]})
    for past in case['history'][-history_len:] if history_len else []:
        user(past['rgb'])
        result.append({'role': 'assistant', 'content': past['action']})
    user(case['rgb'])
    result.append({'role': 'assistant', 'content': '<think>' if reasoning else '<think>\n\n</think>'})
    return result, paths


def audited_rows(root, splits_path=None):
    root = Path(root).resolve()
    source, splits = root / 'episodes.jsonl', Path(splits_path) if splits_path else root / 'splits.json'
    rows, report = audit_episodes(read_jsonl(source), json.loads(splits.read_text(encoding='utf-8')), root, history_len=5)
    return rows, dict(root=str(root), splits_path=str(splits.resolve()), episodes_sha256=sha256_file(source),
                      splits_sha256=sha256_file(splits), report=report)


def prepare(controls_root, history_root, template, output, history_splits=None):
    output = Path(output)
    require(not output.exists(), 'refuse to overwrite a frozen cohort')
    controls, controls_witness = audited_rows(controls_root)
    historical, history_witness = audited_rows(history_root, history_splits)
    selected = []
    for task in ('reach', 'hazard', 'keydoor'):
        candidates = [r for r in controls if r['task'] == task and not r['history']]
        require(len(candidates) >= 8, 'eight initial frames per task required')
        selected.extend((r, 'controls', controls_root, 'expert-action-agreement') for r in candidates[:8])
    by_episode = {}
    for row in historical:
        if row['history'] and row['frame_id'] <= 3:
            by_episode[row['episode_id']] = row
    require(len(by_episode) >= 12, 'twelve recorded-history episodes required')
    selected.extend((r, 'history', history_root, 'recorded-behavior-agreement') for r in list(by_episode.values())[:12])
    cases, references = [], {}
    for row, panel, root, kind in selected:
        case = case_from_row(row, panel, root)
        cases.append(case)
        references[case['case_id']] = {'action': row['action'], 'kind': kind}
    conditions = [
        dict(id='stock', panel='controls', explicit=False, reasoning=True, history_len=0, sample=True),
        dict(id='explicit', panel='controls', explicit=True, reasoning=True, history_len=0, sample=True),
        dict(id='greedy', panel='controls', explicit=True, reasoning=True, history_len=0, sample=False),
        dict(id='nothink', panel='controls', explicit=True, reasoning=False, history_len=0, sample=True),
        dict(id='history0', panel='history', explicit=True, reasoning=True, history_len=0, sample=True),
        dict(id='history1', panel='history', explicit=True, reasoning=True, history_len=1, sample=True),
        dict(id='history3', panel='history', explicit=True, reasoning=True, history_len=3, sample=True),
        dict(id='history3-nothink', panel='history', explicit=True, reasoning=False, history_len=3, sample=True)]
    manifest = {'schema_version': 1, 'cases': cases, 'conditions': conditions,
                'seeds': [20261201, 20261202], 'template_sha256': sha256_file(template),
                'selection': 'first 8 initial frames per expert task; latest frame <=3 with history per first 12 recorded episodes',
                'sampling': {'top_k': 50, 'top_p': 1.0, 'temperature': 1.0},
                'max_new_tokens': 2048, 'per_request_max_seconds': 30,
                'stop_policy': 'nonexecuting planned exhaustive comparison; retain semantic failures; abort hardware/runtime errors',
                'source_witnesses': {name: {k: v for k, v in witness.items() if k != 'report'}
                                     for name, witness in [('controls', controls_witness), ('history', history_witness)]}}
    output.mkdir(parents=True)
    (output / 'cases.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8', newline='\n')
    (output / 'references.json').write_text(json.dumps(references, indent=2), encoding='utf-8', newline='\n')
    (output / 'source-audit.json').write_text(json.dumps({'controls': controls_witness, 'history': history_witness}, indent=2), encoding='utf-8', newline='\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls-root', type=Path, required=True)
    p.add_argument('--history-root', type=Path, required=True)
    p.add_argument('--history-splits', type=Path)
    p.add_argument('--template', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    manifest = prepare(**vars(args))
    print(json.dumps({'cases': len(manifest['cases']), 'manifest_sha256': sha256_file(args.output / 'cases.json')}))


if __name__ == '__main__': main()
