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
REV='92eb0cd636f87df4918786a32cc3b63a3b487548'
RESULT={'complete':False,'revision':REV,'scope':'production Sim image, GO2+arm physics and two camera workers; no DDS or WebRTC viewer; independent empty caches','runs':[],'containers':[]}
def save(name,value):
    path=WORK/name;part=path.with_suffix(path.suffix+'.partial');part.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');part.replace(path)
def preservation():
    before=json.loads((WORK/'containers-before.json').read_text())
    ids=set(subprocess.check_output(DOCKER+['ps','-aq','--no-trunc'],text=True).split())
    missing=sorted(set(before)-ids);changed=[]
    for identity,old in before.items():
        if identity in ids:
            value=json.loads(subprocess.check_output(DOCKER+['inspect',identity],text=True))[0]
            if value['Image']!=old['image'] or value['Name']!=old['name'] or value['State']['Status']!=old['status']:changed.append(identity)
    return {'baseline_count':len(before),'missing':missing,'changed':changed,'all_preserved':not missing and not changed}
def launch(name,argv,cache,image,*,fresh=True,baseline=False,timeout=1500):
    assert cache.parent==WORK/'cache' and not cache.is_symlink()
    if fresh:
        if cache.exists():shutil.rmtree(cache)
        cache.mkdir(mode=0o700,parents=True)
        assert not list(cache.iterdir())
    container='elesim-merry-genesis145-'+name
    probe=subprocess.run(DOCKER+['inspect',container],capture_output=True,text=True)
    assert probe.returncode!=0,'container name already exists: '+container
    inside='/measure/cache/'+cache.name
    pythonpath='/measure/pytest-site:/source:/opt/openrobots/lib/python3.10/site-packages'
    if baseline:pythonpath='/source/payload/runtime/docker/sim/app:/source/payload/runtime/common/protocol:'+pythonpath
    env={'XDG_CACHE_HOME':inside,'GS_CACHE_FILE_PATH':inside+'/genesis','QD_OFFLINE_CACHE_FILE_PATH':inside+'/quadrants','NUMBA_CACHE_DIR':inside+'/numba','CUDA_CACHE_PATH':inside+'/cuda','JAX_COMPILATION_CACHE_DIR':inside+'/jax','PYTHONPATH':pythonpath,'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','USER':'hckang','LOGNAME':'hckang','TORCHINDUCTOR_CACHE_DIR':inside+'/torchinductor'}
    override=Path(PLAN['measure'][-1]).read_text().splitlines()
    for i,line in enumerate(override):
        if line.startswith('    image: '):override[i]='    image: '+json.dumps(image)
    path=WORK/(name+'.compose.yaml');path.write_text('\n'.join(override)+'\n')
    compose=PLAN['base']+['-f',str(path)]
    config=json.loads(subprocess.check_output(compose+['config','--format','json'],text=True))['services'][PLAN['service']]
    assert config['image']==image and config['network_mode']=='none'
    shell='set -e\nsource /opt/ros/humble/setup.bash\nsource /opt/elesim/ros/install/setup.bash\nexec '+shlex.join(argv)
    flags=[]
    for key,value in env.items():flags.extend(['-e',key+'='+value])
    command=compose+['run','-T','--no-deps','--pull','never','--name',container,'--entrypoint','/bin/bash',*flags,PLAN['service'],'-lc',shell]
    assert '--rm' not in command
    print('START',name,'empty_cache',fresh,'image',image,'container',container,flush=True)
    started=time.monotonic();log_path=WORK/(name+'.log');log=log_path.open('w')
    job=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    observed=None
    while job.poll() is None:
        if observed is None:
            inspect=subprocess.run(DOCKER+['inspect',container],capture_output=True,text=True)
            if inspect.returncode==0:
                value=json.loads(inspect.stdout)[0]
                assert value['Config']['Labels'].get('io.elesim.genesis145_task')=='20261029' and value['Image']==image
                assert value['HostConfig']['NetworkMode']=='none' and value['HostConfig']['ReadonlyRootfs']
                devices=value['HostConfig']['DeviceRequests'];assert len(devices)==1 and devices[0]['DeviceIDs']==[PLAN['gpu']]
                expected={(m['source'],m['target'],m['read_only']) for m in PLAN['mounts']}
                actual={(m['Source'],m['Destination'],not m['RW']) for m in value['Mounts'] if m['Type']=='bind'}
                assert expected==actual,(expected,actual)
                observed={'id':value['Id'],'name':container,'image':image,'network':'none','gpu_requests':devices,'cache_empty_before_start':fresh,'cache':str(cache),'mounts':value['Mounts']}
                RESULT['containers'].append(observed);save('production-progress.json',RESULT)
        if time.monotonic()-started>timeout or shutil.disk_usage(ROOT).free<2*1024**3:
            value=json.loads(subprocess.check_output(DOCKER+['inspect',container],text=True))[0]
            assert value['Config']['Labels'].get('io.elesim.genesis145_task')=='20261029'
            subprocess.run(DOCKER+['stop','--time','10',value['Id']],check=True)
            raise RuntimeError(name+' stopped at timeout/disk guard; container preserved')
        time.sleep(.5)
    log.close();wall=time.monotonic()-started;text=log_path.read_text(errors='replace')
    if observed is None:
        print(text,flush=True);raise RuntimeError('container audit missed: '+name)
    print('DONE',name,'exit',job.returncode,'wall_s',wall,'\n'+'\n'.join(text.splitlines()[-8:]),flush=True)
    return job.returncode,wall,text

def probe(name,cache,image,*,baseline=False,fresh=True):
    argv=['python3','-m','workbench.research.support.worker','--metadata','/measure/'+name+'-metadata.json','--module','workbench.research.debug.profile_sim_walking','--role','sim','--simulation-config','/opt/elesim/config/app.installed.yaml','--','/opt/elesim/config/app.installed.yaml','/opt/elesim/data/models/assemblies/zed-mini','--command','0','0','0','--duration','.5','--settle','2','--stop','2','--repeat','1','--cycles','1','--cameras','--keep-target','--output','/measure/'+name+'.jsonl']
    gpu_before=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
    code,wall,text=launch(name,argv,cache,image,baseline=baseline,fresh=fresh)
    clean=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',text)
    physics=re.findall(r'\[runtime\] scene built in ([0-9.]+)s',clean)
    cameras=re.findall(r'\[sim-camera-worker\] (.+?) scene built in ([0-9.]+)s',clean)
    path=WORK/(name+'.jsonl');records=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    configuration=next((row for row in records if row.get('kind')=='configuration'),None)
    summary=next((row for row in records if row.get('kind')=='summary'),None)
    row={'name':name,'exit_code':code,'image_id':image,'same_current_runtime_source':baseline,'container_wall_s':wall,'cache_was_empty':fresh,'cache_path':str(cache),'physics_build_s':float(physics[0]) if physics else None,'camera_build_s':{key:float(value) for key,value in cameras},'startup_wall_s':configuration.get('startup_wall_s') if configuration else None,'summary':summary,'gpu_before':gpu_before}
    RESULT['runs'].append(row);save('production-progress.json',RESULT)
    if code!=0 or not configuration or not summary or not summary.get('completed'):raise RuntimeError(name+' failed; inspect preserved log and raw JSONL')
    return row
try:
    print('WAITING_FOR_PUBLISHED_IMAGE',flush=True)
    deadline=time.monotonic()+5400
    while not (WORK/'release-result.json').is_file():
        if time.monotonic()>deadline:raise TimeoutError('release build did not finish')
        time.sleep(3)
    published=json.loads((WORK/'release-result.json').read_text());assert published['exit_code']==0,published
    manifest=published['manifest'];assert manifest['source_revision']=='git-'+REV
    image=manifest['image_ids']['sim'];RESULT['release']=published
    info=json.loads(subprocess.check_output(DOCKER+['image','inspect',image],text=True))[0]
    assert info['Config']['Labels'].get('io.elesim.install_uuid')=='3fc3487e-0788-4a76-a152-e485144b0d0b'
    print('PUBLISHED_IMAGE_READY',image,flush=True)
    version_code="import importlib.metadata as m; names=('genesis-world','quadrants','numpy','torch'); versions={n:m.version(n) for n in names}; print(versions,flush=True); assert versions['genesis-world']=='1.4.5'; assert versions['quadrants']=='1.3.3'; import genesis as gs, quadrants as qd; from genesis.utils.cache import get_cache_dir; gs.init(backend=gs.cpu); print('GENESIS_CACHE',get_cache_dir(),flush=True); print('QUADRANTS_CACHE',qd.lang.impl.current_cfg().offline_cache_file_path,flush=True); import os; assert qd.lang.impl.current_cfg().offline_cache_file_path==os.environ['QD_OFFLINE_CACHE_FILE_PATH']; gs.destroy()"
    code,wall,text=launch('image-versions',['python3','-c',version_code],WORK/'cache'/'image-versions',image)
    RESULT['versions']={'exit_code':code,'output':text};save('production-progress.json',RESULT)
    if code:raise RuntimeError('actual image version/cache-path gate failed')
    tests=['python3','-m','pytest','-q','-p','pytest_subtests.plugin','-o','cache_dir=/measure/pytest-cache','/source/workbench/tests/apps/sim','--ignore=/source/workbench/tests/apps/sim/rl']
    code,wall,text=launch('image-sim-tests',tests,WORK/'cache'/'image-tests',image)
    RESULT['tests']={'exit_code':code,'wall_s':wall,'tail':text.splitlines()[-24:]};save('production-progress.json',RESULT)
    if code:raise RuntimeError('actual 1.4.5 image Sim regression tests failed before timing')
    probe('image-141-cold',WORK/'cache'/'image-cold141',PLAN['image_id'],baseline=True)
    for i in range(1,4):probe('image-145-cold'+str(i),WORK/'cache'/('image-cold145-'+str(i)),image)
    probe('image-145-warm',WORK/'cache'/'image-cold145-1',image,fresh=False)
    RESULT['complete']=True
except BaseException as exc:
    RESULT['error']=str(exc);traceback.print_exc()
finally:
    RESULT['preservation']=preservation();save('production-result.json',RESULT)
    print('FINAL',json.dumps({key:RESULT.get(key) for key in ('complete','error','preservation')}),flush=True)
