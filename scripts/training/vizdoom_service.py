"""One guarded local vLLM job plus frozen ViZDoom clients and CPU audits."""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from scripts.training.data import require,sha256_file
from scripts.training.hf_backend import require_guard,model_identity
from scripts.training.vizdoom_policy import validate_plan


def run(plan,expect_sha256,upstream,actor,model_root,client_python,warmup_request,seeds,output):
    require_guard();plan_path=Path(plan)
    require(sha256_file(plan_path)==expect_sha256,'frozen plan changed')
    plan=json.loads(plan_path.read_text());validate_plan(plan)
    require(actor in plan['models'] and len(seeds)==len(set(seeds)) and set(seeds)<=set(plan['seeds']),
            'unplanned model job')
    require(1<=len(seeds)<=(2 if plan['phase']=='engineering' else 1),'bounded per-job seed count required')
    require(Path(client_python).is_file(),'isolated CPU client interpreter required')
    model=model_identity(model_root)
    require(model['fingerprint']==plan['models'][actor]['fingerprint'],'model bytes/config differ')
    settings=plan['server']
    require(settings['launcher_sha256']==sha256_file(__file__),'launcher differs from frozen plan')
    require(settings['dtype']=='bfloat16' and settings['max_model_len']==24576 and
            settings['max_num_seqs']==1 and settings['enforce_eager'] is True,'unregistered server settings')
    utilization=settings['gpu_memory_utilization'][actor]
    require(0<utilization<.8,'bounded single-GPU budget required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    name=plan['models'][actor]['served_name'];base_url=f'http://127.0.0.1:{port}/v1'
    command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',str(model_root),
             '--served-model-name',name,'--host','127.0.0.1','--port',str(port),'--dtype','bfloat16',
             '--max-model-len','24576','--max-num-seqs','1','--limit-mm-per-prompt','{"image":6}',
             '--gpu-memory-utilization',str(utilization),'--enforce-eager','--seed','20261201']
    witness={'model':model,'served_name':name,'base_url':base_url,'command':command,'seeds':seeds,
             'plan_sha256':expect_sha256,'launcher_sha256':sha256_file(__file__),
             'runtime':{p:{'version':importlib.metadata.version(p),'path':importlib.util.find_spec(p).origin}
                        for p in ['torch','transformers','vllm']},'python':sys.version,
             'warmup_source_sha256':sha256_file(warmup_request)}
    witness_path=output/'server-witness.json';witness_path.write_text(json.dumps(witness,indent=2))
    import requests
    connection=requests.Session();connection.trust_env=False
    environment=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    client_environment=dict(environment,CUDA_VISIBLE_DEVICES='')
    with (output/'server.log').open('x') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=environment)
        try:
            until=time.monotonic()+240
            while time.monotonic()<until:
                if process.poll() is not None:raise RuntimeError(f'vLLM startup failed: {process.returncode}')
                try:
                    response=connection.get(base_url+'/models',timeout=1,allow_redirects=False)
                    if response.status_code==200:break
                except requests.RequestException:pass
                time.sleep(.5)
            else:raise TimeoutError('vLLM readiness cutoff')
            catalog=response.json();require(any(r['id']==name for r in catalog['data']),'served model name differs')
            (output/'models.json').write_text(json.dumps(catalog,indent=2))
            body=json.loads(Path(warmup_request).read_text());body.update(model=name,max_tokens=16,seed=20261201)
            start=time.monotonic();response=connection.post(base_url+'/chat/completions',json=body,timeout=180,allow_redirects=False)
            raw_warmup={'status':response.status_code,'elapsed_seconds':time.monotonic()-start,'text':response.text,
                        'response_url':response.url,'redirects_followed':len(response.history)}
            (output/'warmup-wire.json').write_text(json.dumps(raw_warmup,indent=2))
            require(response.url==base_url+'/chat/completions' and not response.history and response.status_code==200,
                    'warmup redirect/HTTP error refused')
            warmup={'status':response.status_code,'elapsed_seconds':time.monotonic()-start,'body':response.json()}
            (output/'warmup.json').write_text(json.dumps(warmup,indent=2));response.raise_for_status()
            for seed in seeds:
                episode=output/'episodes'/str(seed)
                args=[str(client_python),'-m','scripts.training.vizdoom_policy','--plan',str(plan_path),
                      '--expect-sha256',expect_sha256,'--upstream',str(upstream),'--actor',actor,'--seed',str(seed),
                      '--base-url',base_url,'--server-witness',str(witness_path),'--output',str(episode)]
                with (output/f'episode-{seed}.log').open('x') as client_log:
                    subprocess.run(args,env=client_environment,stdout=client_log,stderr=subprocess.STDOUT,check=True)
                with (output/f'audit-{seed}.log').open('x') as audit_log:
                    subprocess.run([str(client_python),'-m','scripts.training.vizdoom_policy_audit','--run',str(episode),
                                    '--output',str(output/f'audit-{seed}.json')],env=client_environment,
                                   stdout=audit_log,stderr=subprocess.STDOUT,timeout=180,check=True)
                print('FROZEN_EPISODE_AND_INPUT_REPLAY_COMPLETE',actor,seed,flush=True)
            marker={str(seed):sha256_file(output/f'audit-{seed}.json') for seed in seeds}
            (output/'complete.json').write_text(json.dumps(marker,indent=2))
        finally:
            connection.close()
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','upstream','model-root','client-python','warmup-request','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expect-sha256',required=True);p.add_argument('--actor',choices=['08','2b'],required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    run(**vars(p.parse_args()))


if __name__=='__main__':main()
