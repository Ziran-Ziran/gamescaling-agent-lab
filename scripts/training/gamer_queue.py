"""Bounded frozen jobs with cooperative lock waiting, never model-output retries."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

from scripts.resource_guard import run_bounded
from scripts.training.data import require,sha256_file


def run_when_available(command,lock,seconds,latest_start,*,run=run_bounded,
                       now=lambda:datetime.now(timezone.utc),sleep=time.sleep,
                       output=None,on_busy=lambda:None):
    require(latest_start.tzinfo is not None,'latest-start must include timezone')
    while now()<latest_start:
        try:return run(command,lock,seconds)
        except FileExistsError as exc:
            # Only an acquisition collision may be queued. Never retry a started model.
            if not exc.filename or Path(exc.filename).resolve()!=Path(lock).resolve():raise
            if output is not None and Path(output).exists():raise
            on_busy();sleep(1)
    return 78


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['model','manifest','template','output-root','lock']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--latest-start',required=True)
    p.add_argument('--seconds',type=int,default=600,choices=range(1,1201))
    p.add_argument('--panel',choices=['controls','history'],required=True)
    args=p.parse_args()
    latest=datetime.fromisoformat(args.latest_start)
    require(latest.tzinfo is not None,'latest-start must include timezone')
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    require(manifest['seeds'] and len(manifest['seeds'])==len(set(manifest['seeds'])),'unique frozen seeds required')
    args.output_root.mkdir(parents=True,exist_ok=False)
    with (args.output_root/'queue.jsonl').open('x',encoding='utf-8') as log:
        def emit(event,**values):
            row={'event':event,'utc':datetime.now(timezone.utc).isoformat(),**values}
            log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
        emit('plan',manifest_sha256=sha256_file(args.manifest),seeds=manifest['seeds'],
             python=sys.executable,source_sha256=sha256_file(__file__),latest_start=latest.isoformat())
        for seed in manifest['seeds']:
            output=args.output_root/f'seed-{seed}'
            require(not output.exists(),'never overwrite or automatically resume a model run')
            command=[sys.executable,'-m','scripts.training.gamer_compare','--model',str(args.model),
                     '--manifest',str(args.manifest),'--template',str(args.template),
                     '--panel',args.panel,'--seed',str(seed),'--output',str(output)]
            emit('pending',seed=seed)
            waiting=[False]
            def busy():
                if not waiting[0]:emit('waiting_for_existing_lock',seed=seed);waiting[0]=True
            result=run_when_available(command,args.lock,args.seconds,latest,output=output,on_busy=busy)
            emit('finished' if result==0 else 'stopped',seed=seed,exit_code=result)
            if result!=0:raise SystemExit(result)
        emit('complete',jobs=len(manifest['seeds']))


if __name__=='__main__':main()
