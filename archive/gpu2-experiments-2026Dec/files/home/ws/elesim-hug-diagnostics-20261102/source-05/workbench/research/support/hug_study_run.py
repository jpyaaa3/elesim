"""Run an offline CPU hug diagnostic in the existing generated Pilot service.

This server-specific helper never starts registered runtime instances, builds
images, mounts hardware/caches/secrets, or removes retained Docker resources.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


INSTALL_TASK = Path('/home/hckang/ws/elesim-scan-cycle-20261030')
ENGINE = '2ee9c1c8-0d97-43a9-82eb-dfef7cda0ae3'
DOCKER = ['docker','--context','default']


def read_json(argv):
    return json.loads(subprocess.check_output(argv,text=True))


def inventory():
    ids = subprocess.check_output(DOCKER+['ps','-aq','--no-trunc'],text=True).split()
    return {row['Id']:dict(name=row['Name'],image=row['Image'],status=row['State']['Status'])
            for row in read_json(DOCKER+['inspect',*ids])} if ids else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--job',choices=('tests','smoke','full'),required=True)
    parser.add_argument('--budget',type=float,default=8.)
    args = parser.parse_args()
    task,source = args.task.resolve(strict=True),args.source.resolve(strict=True)
    assert source.is_relative_to(task) and source.is_dir()
    assert subprocess.check_output(DOCKER+['info','--format','{{.ID}}'],text=True).strip() == ENGINE
    prep = json.loads((INSTALL_TASK/'preparation.json').read_text())
    image = prep['image_ids']['pilot']
    info = read_json(DOCKER+['image','inspect',image])[0]
    assert info['Id'] == image
    assert info['Config']['Labels']['io.elesim.install_uuid'] == prep['install_uuid']
    assert prep['install_uuid'] == '6c83e40f-8d1e-48b5-83c3-286cc8d7f50b'
    template = json.loads((INSTALL_TASK/'cycle-30/run.json').read_text())['services']['pilot']
    assert template['image_id'] == image
    service = template['key']
    name = 'hug-'+args.job+'-'+str(time.time_ns())
    job = task/name;job.mkdir()
    output = job/'output';output.mkdir()
    before = inventory()
    manifest = {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source.rglob('*.py'))}
    assert 'workbench/research/analysis/hug_diagnostics.py' in manifest
    (job/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (job/'containers-before.json').write_text(json.dumps(before,indent=2)+'\n')
    environment = dict(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='/study/source',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',PYTHONUNBUFFERED='1')
    override = job/'cpu.compose.yaml'
    override.write_text('\n'.join(['services:','  '+service+':',
        '    image: '+json.dumps(image),'    entrypoint: !override ["python3"]',
        '    command: !reset []','    working_dir: /study/source',
        '    user: '+json.dumps(f'{os.getuid()}:{os.getgid()}'),
        '    read_only: true','    network_mode: none','    networks: !reset []',
        '    ports: !reset []','    depends_on: !reset {}','    devices: !reset []',
        '    deploy: !reset {}','    restart: "no"','    privileged: false','    ipc: private',
        '    cap_drop: !override [ALL]','    cpus: 2.0','    mem_limit: 2g',
        '    environment: !override '+json.dumps(environment),
        '    labels:', '      io.elesim.diagnostic: hug-geometry',
        '    volumes: !override '+json.dumps([
            dict(type='bind',source=str(source),target='/study/source',read_only=True),
            dict(type='bind',source=str(output),target='/study/output')]),
        "    tmpfs: !override ['/tmp:exec,mode=1777,size=256m']"])+'\n')
    prefix = INSTALL_TASK/'install'
    compose = [str(prefix/'bin/elesim-compose'),'--profile','tools',
        '-f',str(prefix/'containers/compose.yaml'),'-f',str(prefix/'containers/compose.instances.yaml'),
        '-f',str(override)]
    resolved = read_json(compose+['config','--format','json'])['services'][service]
    assert resolved['network_mode']=='none' and not resolved.get('deploy',{}).get('resources',{}).get('reservations',{}).get('devices')
    assert len(resolved['volumes'])==2 and resolved['read_only']
    if args.job == 'tests':
        command = ['-m','unittest','workbench.tests.research.analysis.test_hug_diagnostics',
            'workbench.tests.research.analysis.test_hug_diagnostic_report','-v']
    else:
        command = ['-m','workbench.research.analysis.hug_diagnostics',
            '--reference','/study/source/reference/hug.py','--output','/study/output/study',
            '--budget',str(args.budget)]
        if args.job == 'smoke':
            command += ['--cases','circle-160','rectangle','--legacy-budget','1']
    record = dict(job=name,image_id=image,install_uuid=prep['install_uuid'],source=str(source),
        command=command,started=time.time(),complete=False,
        scope='Offline CPU-only generated Pilot service; registered instances unchanged.')
    (job/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(job=str(job),container=name)),flush=True)
    container_id = None
    try:
        with (job/'run.log').open('w') as log:
            process = subprocess.run(compose+['run','-T','--no-deps','--pull','never',
                '--name',name,service,*command],stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        record['exit_code'] = process.returncode
    finally:
        probe = subprocess.run(DOCKER+['inspect',name],capture_output=True,text=True)
        if probe.returncode == 0:
            row = json.loads(probe.stdout)[0];container_id = row['Id']
            assert row['Image']==image and row['Config']['Labels']['io.elesim.install_uuid']==prep['install_uuid']
            if row['State']['Running']:
                subprocess.run(DOCKER+['stop','--time','20',container_id],check=True,timeout=40)
                row = read_json(DOCKER+['inspect',container_id])[0]
            record['container'] = dict(id=container_id,state=row['State']['Status'],
                exit_code=row['State']['ExitCode'],network=row['HostConfig']['NetworkMode'],
                device_requests=row['HostConfig'].get('DeviceRequests'),mounts=row['Mounts'])
            assert row['HostConfig']['NetworkMode']=='none' and not row['HostConfig'].get('DeviceRequests')
        after = inventory()
        missing = sorted(set(before)-set(after))
        changed = [key for key in before if key in after and before[key]!=after[key]]
        record['preservation'] = dict(before=len(before),after=len(after),missing=missing,changed=changed)
        after_manifest = {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob('*.py'))}
        record['source_unchanged'] = manifest==after_manifest
        record['finished'] = time.time()
        record['complete'] = bool(record.get('exit_code')==0 and container_id and not missing
            and not changed and record['source_unchanged'])
        (job/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)
    return 0 if record['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
