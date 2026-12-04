from pathlib import Path
import subprocess
import time
import sys
work=Path('/home/hckang/ws/elesim-genesis145-20261029')
for attempt in range(120):
    status=subprocess.check_output(['docker','inspect','elesim-merry-genesis145-overlay-setup2','--format','{{.State.Status}} {{.State.ExitCode}}'],text=True).strip()
    if status.startswith('exited '):
        if status!='exited 0':raise SystemExit('setup failed: '+status)
        break
    time.sleep(1)
else:raise SystemExit('setup timed out')
raise SystemExit(subprocess.call([sys.executable,'-u',str(work/'measure-driver.py')]))
