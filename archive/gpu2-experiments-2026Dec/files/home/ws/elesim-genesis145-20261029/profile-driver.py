from pathlib import Path
import json
import pstats
import time
import traceback
WORK=Path('/home/hckang/ws/elesim-genesis145-20261029')
source=(WORK/'production-driver.py').read_text()
exec(compile(source[:source.index('\ntry:\n    print(\'WAITING_FOR_PUBLISHED_IMAGE\'')],str(WORK/'production-driver.py'),'exec'))
try:
    deadline=time.monotonic()+5400
    print('WAITING_FOR_UNPROFILED_MEASUREMENTS',flush=True)
    while not (WORK/'final-result.json').is_file():
        if time.monotonic()>deadline:raise TimeoutError('ordinary measurements did not finish')
        time.sleep(3)
    measured=json.loads((WORK/'final-result.json').read_text())
    image=measured['release']['manifest']['image_ids']['sim']
    assert measured['complete'],measured.get('error')
    worker_args=['workbench.research.support.worker','--metadata','/measure/profile145-metadata.json','--module','workbench.research.debug.profile_sim_walking','--role','sim','--simulation-config','/opt/elesim/config/app.installed.yaml','--','/opt/elesim/config/app.installed.yaml','/opt/elesim/data/models/assemblies/zed-mini','--command','0','0','0','--duration','.5','--settle','2','--stop','2','--repeat','1','--cycles','1','--keep-target','--output','/measure/profile145.jsonl']
    code='import cProfile, runpy, sys\nimport genesis as gs\noriginal_build=gs.Scene.build\ndef profile_build(self,*args,**kwargs):\n    profile=cProfile.Profile()\n    try:\n        return profile.runcall(original_build,self,*args,**kwargs)\n    finally:\n        profile.dump_stats("/measure/profile145-build.pstats")\ngs.Scene.build=profile_build\nsys.argv='+repr(worker_args)+'\nrunpy.run_module("workbench.research.support.worker",run_name="__main__")\n'
    exit_code,wall,text=launch('profile145',['python3','-c',code],WORK/'cache'/'profile145',image,timeout=1800)
    stats=pstats.Stats(str(WORK/'profile145-build.pstats'))
    rows=[]
    for key,value in stats.stats.items():
        cc,nc,tt,ct,callers=value
        rows.append({'file':key[0],'line':key[1],'function':key[2],'primitive_calls':cc,'calls':nc,'self_s':tt,'cumulative_s':ct})
    RESULT.update(complete=exit_code==0,exit_code=exit_code,container_wall_s=wall,
        scope='cProfile only around Genesis Scene.build; physical scene only; cameras omitted; same GO2+arm/target/physics settings; profiler overhead included',
        total_profile_s=stats.total_tt,total_calls=stats.total_calls,
        top_cumulative=sorted(rows,key=lambda row:row['cumulative_s'],reverse=True)[:50],
        top_self=sorted(rows,key=lambda row:row['self_s'],reverse=True)[:40],
        genesis_functions=sorted([row for row in rows if '/genesis/' in row['file']],key=lambda row:row['cumulative_s'],reverse=True)[:35],
        quadrants_functions=sorted([row for row in rows if '/quadrants/' in row['file']],key=lambda row:row['cumulative_s'],reverse=True)[:25])
    print('PROFILE_TOP',json.dumps(RESULT['top_cumulative'][:16]),flush=True)
except BaseException as exc:
    RESULT['error']=str(exc);traceback.print_exc()
finally:
    RESULT['preservation']=preservation();save('profile145-result.json',RESULT)
    print('PROFILE_FINAL',json.dumps({key:RESULT.get(key) for key in ('complete','error','preservation')}),flush=True)
