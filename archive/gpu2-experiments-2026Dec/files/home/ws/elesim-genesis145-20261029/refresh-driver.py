import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/home/hckang/ws/newsim')
WORK=Path('/home/hckang/ws/elesim-genesis145-20261029')
REV='92eb0cd636f87df4918786a32cc3b63a3b487548'
CHECKOUT=Path('/home/hckang/ws/newsim_dev/elesim')
def save(name,data):
    path=WORK/name
    path.write_text(json.dumps(data,indent=2)+'\n')
def run(args,**kwargs):
    print('RUN',args,flush=True)
    result=subprocess.run(args,check=True,**kwargs)
    return result
owner=json.loads((ROOT/'install-ownership.json').read_text())
assert owner['install_uuid']=='3fc3487e-0788-4a76-a152-e485144b0d0b'
assert subprocess.check_output(['docker','--context',owner['docker']['context'],'info','--format','{{.ID}}'],text=True).strip()==owner['docker']['engine_id']
assert not subprocess.check_output(['git','status','--porcelain'],cwd=CHECKOUT,text=True).strip(),'remote checkout has changes'
run(['git','fetch','origin','main'],cwd=CHECKOUT)
run(['git','merge','--ff-only',REV],cwd=CHECKOUT)
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=CHECKOUT,text=True).strip()==REV
source=(CHECKOUT/'installer/install.sh').read_bytes()
assert hashlib.sha256(source).hexdigest()=='44320bcbfaa675d328c94bda0abb142b973af316ff0bd9b7c232cb4f63e33c0f'
text=source.decode()
assert text.count('  run --rm -i\n')==1
text=text.replace('  run --rm -i\n','  run -i --name elesim-merry-genesis145-setup-92eb0cd\n')
install=WORK/'install-keep-containers.sh';install.write_text(text);install.chmod(0o700)
original=(ROOT/'bin/elesim-update').read_text()
lines=original.splitlines()
bootstrap=[i for i,line in enumerate(lines) if line.startswith('curl -fsSL ') and 'installer/install.sh' in line]
handoff=[i for i,line in enumerate(lines) if line.startswith('exec ') and '/bin/elesim-release ' in line]
assert len(bootstrap)==len(handoff)==1
lines[bootstrap[0]]=f'ELESIM_REPOSITORY="$repository" ELESIM_REF="$ref" ELESIM_INVOCATION_DIR={ROOT} ELESIM_SCOPED_UPDATE=1 ELESIM_SOURCE_REVISION_FILE="$release_revision_file" bash {install} --state {ROOT}/install-state.json update'
lines[handoff[0]]="printf '%s\\n' '[genesis145] artifacts refreshed; publication runs separately with container cleanup disabled.'"
refresh=WORK/'refresh-no-delete.sh';refresh.write_text('\n'.join(lines)+'\n');refresh.chmod(0o700)
run(['bash','-n',str(refresh)])
run(['bash','-n',str(install)])
save('refresh-plan.json',{'revision':REV,'bootstrap_sha256':hashlib.sha256(source).hexdigest(),'preserve_containers':True,'refresh_script':str(refresh),'bootstrap_script':str(install)})
env=os.environ.copy();env.update(ELESIM_REF=REV,ELESIM_NO_OPEN='1',ELESIM_BUILD_PROGRESS='plain')
job=subprocess.Popen(['bash',str(refresh)],env=env,start_new_session=True)
while job.poll() is None:
    disk=os.statvfs(ROOT)
    free=disk.f_bavail*disk.f_frsize
    if free<2*1024**3:
        os.killpg(job.pid,signal.SIGTERM)
        raise RuntimeError('update stopped before free disk falls below 2 GiB')
    time.sleep(2)
save('refresh-result.json',{'exit_code':job.returncode,'revision':REV})
if job.returncode:raise SystemExit(job.returncode)
state=json.loads((ROOT/'install-state.json').read_text())
assert ('git-'+REV) in state['source_root']
print('REFRESH_COMPLETE',state['source_root'],flush=True)
