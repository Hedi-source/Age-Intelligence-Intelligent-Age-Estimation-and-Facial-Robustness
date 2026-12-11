"""Temporary localhost Next.js -> Python parity check on fixed training data only."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1]


def wait(url,process,timeout=300):
    start=time.perf_counter()
    while time.perf_counter()-start<timeout:
        if process.poll() is not None:raise RuntimeError('Temporary service exited; inspect smoke log')
        try:
            with urllib.request.urlopen(url,timeout=2) as response:
                if response.status==200:return
        except (OSError,TimeoutError):pass
        time.sleep(.5)
    raise RuntimeError('Temporary service readiness timeout')


def main():
    import psutil
    out=ROOT/'artifacts/mivolo_full_stack_smoke';out.mkdir(parents=True,exist_ok=True)
    for port in [8011,3011]:
        with socket.socket() as test:test.bind(('127.0.0.1',port))
    processes=[];logs=[];started=time.perf_counter();report={}
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    try:
        for name,command,cwd,env in [
            ('backend',[sys.executable,str(ROOT/'scripts/serve_mivolo_backend.py'),'--port','8011'],ROOT,os.environ.copy()),
            ('frontend',[shutil.which('node'),str(ROOT/'frontend/node_modules/next/dist/bin/next'),'start','--hostname','127.0.0.1','--port','3011'],ROOT/'frontend',dict(os.environ,AGELENS_BACKEND_URL='http://127.0.0.1:8011'))]:
            log=(out/f'{name}.log').open('w');logs.append(log)
            processes.append(subprocess.Popen(command,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=flags))
        wait('http://127.0.0.1:8011/health',processes[0]);wait('http://127.0.0.1:3011/prediction/photo',processes[1])
        fixtures=json.loads((ROOT/'artifacts/mivolo_pilot/fixture_manifest.json').read_text())
        image=(ROOT/'datasets/UTKFace')/fixtures['rows'][0]['filename']
        assert hashlib.sha256(image.read_bytes()).hexdigest()==fixtures['rows'][0]['sha256']
        boundary='mivolo-parity-fixed-boundary'
        body=(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="training.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()+image.read_bytes()+f'\r\n--{boundary}--\r\n'.encode())
        results=[]
        for url in ['http://127.0.0.1:8011/api/v1/predict','http://127.0.0.1:3011/api/predict']:
            request=urllib.request.Request(url,data=body,headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
            with urllib.request.urlopen(request,timeout=60) as response:results.append(json.load(response))
        assert results[0]==results[1]
        with urllib.request.urlopen('http://127.0.0.1:3011/prediction/photo') as response:html=response.read().decode()
        assert 'Scientific Details' in html and '<details>' in html and 'Estimated Age Range' not in html
        report=dict(proxy_response_identical_to_backend=True,age=results[1]['age_years'],
            both_scientific_levels=list(results[1]['scientific_intervals']),
            collapsed_scientific_section_in_html=True,final_test_or_calibration_images_opened=False)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                try:
                    children=psutil.Process(process.pid).children(recursive=True)
                    for child in children:child.terminate()
                    process.terminate();process.wait(timeout=10)
                except psutil.NoSuchProcess:pass
        for log in logs:log.close()
    report.update(temporary_services_stopped=True,elapsed_seconds=time.perf_counter()-started)
    (out/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
