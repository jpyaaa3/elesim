from pathlib import Path
import json
import traceback
WORK=Path('/home/hckang/ws/elesim-genesis145-20261029')
source=(WORK/'production-driver.py').read_text()
prefix=source[:source.index('\ntry:\n    print(\'WAITING_FOR_PUBLISHED_IMAGE\'')]
exec(compile(prefix,str(WORK/'production-driver.py'),'exec'))
previous=json.loads((WORK/'production-result.json').read_text())
RESULT['versions']=previous['versions'];RESULT['tests']=previous['tests'];RESULT['release']=previous['release']
RESULT['first_probe_failure']={'error':previous['error'],'runs':previous['runs']}
RESULT['measurement_source_revision']='70757e6'
image=RESULT['release']['manifest']['image_ids']['sim']
assert RESULT['tests']['exit_code']==0
try:
    for i in range(1,4):probe('final-145-cold'+str(i),WORK/'cache'/('final-cold145-'+str(i)),image)
    probe('final-145-warm',WORK/'cache'/'final-cold145-1',image,fresh=False)
    probe('final-141-cold',WORK/'cache'/'final-cold141',PLAN['image_id'],baseline=True)
    RESULT['complete']=True
except BaseException as exc:
    RESULT['error']=str(exc);traceback.print_exc()
finally:
    RESULT['preservation']=preservation();save('final-result.json',RESULT)
    print('FINAL',json.dumps({key:RESULT.get(key) for key in ('complete','error','preservation')}),flush=True)
