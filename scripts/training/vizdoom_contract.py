"""Pinned official ViZDoom source and engineering clock contract; no downloads."""
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys

from scripts.training.data import require

UPSTREAM_COMMIT='6166c94c9c8803524e8e9636680e69942e9fbfaa'
SOURCE_FILES={
    "LICENSE": "d645695673349e3947e8e5ae42332d0ac3164cd7",
    "evaluation/README.md": "cd6d18dc01449472c63c5b74ee24702f9e1d15d1",
    "evaluation/REQUIREMENTS.md": "e3febe6a51678e71fb85ac77dfdc6a4db9cfb7f2",
    "evaluation/THIRD_PARTY_NOTICES.md": "27ff62bac6eecd01c666f4b8ff809792c73bfc73",
    "evaluation/bench_eval/vizdoom/configs/doom_suite.yaml": "ff2b2737b2d6b4f1fc9807d66b864bb834fe4825",
    "evaluation/bench_eval/vizdoom/configs/objectives.json": "503c208e1d3dd76f40fc01b0ccb10df19b0276ca",
    "evaluation/bench_eval/vizdoom/docker/eval_vzd.sh": "26f8aa4fd94b54ff2c33184bd04bb57eceb37242",
    "evaluation/bench_eval/vizdoom/docker/vzd_action_stats.py": "96cddbf8c4aba9e2c76003ae0880f760cf284d3c",
    "evaluation/bench_eval/vizdoom/docker/vzd_aggregate.py": "f2eace06395de80b089ad98f325a5d5d97298242",
    "evaluation/bench_eval/vizdoom/docker/vzd_check_sanity.py": "8b09920eb11506199572b79a71cc99ff9cb55c9d",
    "evaluation/bench_eval/vizdoom/docker/vzd_plan_workers.py": "87e0527dc3bbe5e25939add7cc8801964512673f",
    "evaluation/bench_eval/vizdoom/scripts/run_benchmark.py": "a4d705d5928fbc6d9782d721e7c79fbfdfb242eb",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/__init__.py": "ac8e6ae726cb532f3ed4c86b171750f8db2ebeb6",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/action.py": "cdc7b051d634a4456a4b4313a068b1727dc294e0",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/agent.py": "67382c388f537c456c2daa3d7ce90c7865df9298",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/chat_template_history_think.jinja": "e7d779c0f8570a37b989d567fe40d562a403d77e",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/env.py": "2dfb40055016ddba02857155cc72957c674cd20a",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/games.py": "f202699a7bbce8cc27e34e8d9c4101db869e0083",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/objectives.py": "6ebc975b9a5d16f2565a9a55ae9e81de51534d2f",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/prompts.py": "1edccae47baf61299f62e44c1735b16a348757a5",
    "evaluation/bench_eval/vizdoom/vizdoom_arena/runner.py": "d6d69571b02d9ca824b136a1f7e259c334a28f97",
    "evaluation/requirements/vizdoom.txt": "baf9c2d8cb7999b098eb695361ce6f4d849d364a",
    "evaluation/scripts/run_bench.sh": "7b5082a48bdaa7a44f45ded2d6823451630a6ae9",
    "evaluation/upstream-licenses/DirectFuturePrediction-MIT.txt": "9c8c6b72ebd34d88e10714fe884f9958accbfe6e",
    "evaluation/upstream-licenses/SOURCES.json": "53be7f9ad27c162f1bfc3f5b53765f1cee104afd",
    "evaluation/upstream-licenses/ViZDoom-UPSTREAM-LICENSE-NOTE.txt": "7f531bc1ec0e435e12d96c48cc62fba809577353"
}
SCENARIOS={'defend_the_line':'ec7e781bfb25f73495f5de30fbbe37a97ecf8b53'}
ENGINEERING_SEEDS=(20261201,20261202)
PREFIX='evaluation/bench_eval/vizdoom/vizdoom_arena/'

def verify_files(root,expected):
    root=Path(root).resolve(strict=True);report={}
    for name,digest in sorted(expected.items()):
        relative=Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts,'source path must be relative')
        path=(root/relative).resolve(strict=True)
        require(path.is_relative_to(root),'source path must remain relative to root')
        raw=path.read_bytes()
        actual=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        require(actual==digest,'upstream source identity mismatch: '+name)
        report[name]={'git_blob':actual,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    return report

def verify_upstream(root,game='defend_the_line'):
    require(game in SCENARIOS,'only audited scenario supported')
    return verify_files(root,{**SOURCE_FILES,PREFIX+'scenarios/'+game+'.wad':SCENARIOS[game]})

def load_upstream(root,game='defend_the_line'):
    verify_upstream(root,game)
    package=Path(root).resolve()/PREFIX
    alias='_gamer_vizdoom_'+hashlib.sha256(str(package).encode()).hexdigest()[:16]
    if alias not in sys.modules:
        spec=importlib.util.spec_from_file_location(alias,package/'__init__.py',submodule_search_locations=[str(package)])
        module=importlib.util.module_from_spec(spec);sys.modules[alias]=module
        spec.loader.exec_module(module)
    return {name:importlib.import_module(alias+'.'+name) for name in ['action','env','games']}

def engineering_seed(value):
    require(type(value) is int and value in ENGINEERING_SEEDS,'only two frozen engineering seeds supported')
    return value

def control_action(policy):
    require(policy in ['idle','fire','spin_fire'],'unknown engineering control')
    mouse='40 0 0' if policy=='spin_fire' else '0 0 0'
    group='' if policy=='idle' else 'LB'
    return '<|action_start|>'+mouse+' ; '+' ; '.join([group]*6)+'<|action_end|>'

def clock_transition(before,after,done):
    require(type(before) is type(after) is int and type(done) is bool,'integer engine tic counters required')
    used=after-before
    require(before>=0 and 1<=used<=6 and (done or used==6),'invalid engine tic transition')
    return {'nominal_chunk_ms':200,'engine_tic_hz':35,'executed_tics':used,'engine_ms':used*1000/35}
