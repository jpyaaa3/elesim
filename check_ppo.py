from pathlib import Path
import sys,json,hashlib
from workbench.research.experiments.hug_reverse_rl.data import load_plan
from workbench.research.experiments.hug_reverse_rl.schedule import Curriculum
e=Path(sys.argv[1])/'workbench/evidence/generated'
p=next(e.glob('hug-reverse-ppo-leg*'))
plan,path=load_plan(p/'plan')
r=json.loads((p/'training/model_final.pt.curriculum.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(p/'training/model_final.pt')==r['checkpoint_sha256']
assert r['source_sha256']==plan['source_sha256'] and r['reference_path_sha256']==plan['reference_path_sha256']
assert sha(e/'mapper-collision-20261107/mapper.html')==plan['reverse_plan']['source']['html_sha256']
c=Curriculum(len(plan['pool_ticks']),plan['curriculum']);c.load_state_dict(r['curriculum']);print('PPO',len(path),c.frontier,c.steps)
