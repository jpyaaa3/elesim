from pathlib import Path
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import traceback
WORK=Path('/home/hckang/ws/elesim-genesis145-20261029')
ROOT=Path('/home/hckang/ws/newsim')
PLAN=json.loads((WORK/'measure-plan.json').read_text())
DOCKER=PLAN['docker']
RESULT={'complete':False,'environment':'existing Sim image with an isolated 1.4.5 venv; immutable release build blocked by disk space','runs':[],'containers':[]}
def save(name,value):
    (WORK/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def audit():
    before=json.loads((WORK/'containers-before.json').read_text())
    ids=set(subprocess.check_output(DOCKER+['ps','-aq','--no-trunc'],text=True).split())
    missing=sorted(set(before)-ids)
    changed=[]
    for identity,old in before.items():
        if identity in ids:
            value=json.loads(subprocess.check_output(DOCKER+['inspect',identity],text=True))[0]
            if value['Image']!=old['image'] or value['Name']!=old['name']:changed.append(identity)
    return {'baseline_count':len(before),'missing':missing,'changed_image_or_name':changed,'all_preserved':not missing and not changed}
def launch(name,argv,cache,*,fresh=True,timeout=1200):
    if fresh:
        assert cache.parent==WORK/'cache' and not cache.is_symlink()
        if cache.exists():shutil.rmtree(cache)
        cache.mkdir(mode=0o700,parents=True)
        assert not list(cache.iterdir())
    container='elesim-merry-genesis145-'+name
    inside='/measure/cache/'+cache.name
    flags=[]
    for key,value in {'XDG_CACHE_HOME':inside,'NUMBA_CACHE_DIR':inside+'/numba','CUDA_CACHE_PATH':inside+'/cuda','JAX_COMPILATION_CACHE_DIR':inside+'/jax','PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1'}.items():flags.extend(['-e',key+'='+value])
    shell='set -e\nsource /opt/ros/humble/setup.bash\nsource /opt/elesim/ros/install/setup.bash\nexec '+shlex.join(argv)
    command=PLAN['measure']+['run','-T','--no-deps','--pull','never','--name',container,'--entrypoint','/bin/bash',*flags,PLAN['service'],'-lc',shell]
    assert '--rm' not in command
    log_path=WORK/(name+'.log');started=time.monotonic()
    print('START',name,'empty_cache',fresh,'container',container,flush=True)
    log=log_path.open('w')
    job=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    observed=None
    while job.poll() is None:
        if observed is None:
            probe=subprocess.run(DOCKER+['inspect',container],capture_output=True,text=True)
            if probe.returncode==0:
                value=json.loads(probe.stdout)[0];labels=value['Config']['Labels']
                assert labels.get('io.elesim.genesis145_task')=='20261029'
                assert value['Image']==PLAN['image_id']
                assert value['HostConfig']['NetworkMode']=='none'
                devices=value['HostConfig']['DeviceRequests'];assert len(devices)==1 and devices[0]['DeviceIDs']==[PLAN['gpu']]
                observed={'id':value['Id'],'name':container,'image':value['Image'],'network':'none','gpu_requests':devices,'mounts':value['Mounts']}
                RESULT['containers'].append(observed);save('measure-progress.json',RESULT)
        if time.monotonic()-started>timeout or shutil.disk_usage(ROOT).free<1024**3:
            value=json.loads(subprocess.check_output(DOCKER+['inspect',container],text=True))[0]
            assert value['Config']['Labels'].get('io.elesim.genesis145_task')=='20261029'
            subprocess.run(DOCKER+['stop','--time','10',value['Id']],check=True)
            raise RuntimeError(name+' stopped at timeout/disk guard; container preserved')
        time.sleep(.5)
    log.close()
    elapsed=time.monotonic()-started
    text=log_path.read_text(errors='replace')
    print('DONE',name,'exit',job.returncode,'wall_s',elapsed,'\n'+'\n'.join(text.splitlines()[-5:]),flush=True)
    assert observed is not None,'container audit missed'
    return job.returncode,elapsed,text

def probe(name,python,cache,*,fresh=True):
    mod='workbench.research.debug.profile_sim_walking'
    argv=[python,'-m','workbench.research.support.worker','--metadata','/measure/'+name+'-metadata.json','--module',mod,'--role','sim','--simulation-config','/opt/elesim/config/app.installed.yaml','--','/opt/elesim/config/app.installed.yaml','/opt/elesim/data/models/assemblies/zed-mini','--command','0','0','0','--duration','.5','--settle','2','--stop','2','--repeat','1','--cycles','1','--cameras','--keep-target','--output','/measure/'+name+'.jsonl']
    code,wall,text=launch(name,argv,cache,fresh=fresh)
    text=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',text)
    physics=re.findall(r'\[runtime\] scene built in ([0-9.]+)s',text)
    cameras=re.findall(r'\[sim-camera-worker\] (.+?) scene built in ([0-9.]+)s',text)
    path=WORK/(name+'.jsonl');records=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    configuration=next((row for row in records if row.get('kind')=='configuration'),None)
    summary=next((row for row in records if row.get('kind')=='summary'),None)
    row={'name':name,'exit_code':code,'container_wall_s':wall,'cache_was_empty':fresh,'cache_path':str(cache),'physics_build_s':float(physics[0]) if physics else None,'camera_build_s':{key:float(value) for key,value in cameras},'startup_wall_s':configuration.get('startup_wall_s') if configuration else None,'summary':summary}
    RESULT['runs'].append(row);save('measure-progress.json',RESULT)
    if code!=0 or not configuration or not summary or not summary.get('completed'):raise RuntimeError(name+' failed; inspect preserved log and raw JSONL')
    return row
try:
    value=json.loads(subprocess.check_output(DOCKER+['inspect','elesim-merry-genesis145-overlay-setup2'],text=True))[0]
    assert value['State']['Status']=='exited' and value['State']['ExitCode']==0,'1.4.5 venv setup incomplete'
    version=[ '/measure/venv145/bin/python','-c',"import importlib.metadata as m; print({n:m.version(n) for n in ('genesis-world','quadrants','numpy','torch','pytest')}); assert m.version('genesis-world')=='1.4.5'; assert m.version('quadrants')=='1.3.3'" ]
    code,wall,text=launch('versions',version,WORK/'cache'/'versions')
    if code:raise RuntimeError('1.4.5 version gate failed')
    RESULT['versions']=text
    tests=['/measure/venv145/bin/python','-m','pytest','-q','-p','pytest_subtests.plugin','-o','cache_dir=/measure/pytest-cache','/source/workbench/tests/apps/sim']
    code,wall,text=launch('sim-tests',tests,WORK/'cache'/'tests')
    RESULT['tests']={'exit_code':code,'wall_s':wall,'tail':text.splitlines()[-16:]};save('measure-progress.json',RESULT)
    if code:raise RuntimeError('Sim regression tests failed before timing')
    probe('141-cold','python3',WORK/'cache'/'cold141')
    for index in range(1,4):probe('145-cold'+str(index),'/measure/venv145/bin/python',WORK/'cache'/('cold145-'+str(index)))
    probe('145-warm','/measure/venv145/bin/python',WORK/'cache'/'cold145-1',fresh=False)
    RESULT['complete']=True
except BaseException as exc:
    RESULT['error']=str(exc);traceback.print_exc()
finally:
    RESULT['preservation']=audit()
    save('measure-result.json',RESULT)
    print('FINAL',json.dumps({key:RESULT.get(key) for key in ('complete','error','preservation')}),flush=True)
