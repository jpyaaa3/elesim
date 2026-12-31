"""Three exposed cases, including all seven controls. No unseen credit."""
import json
from .go2_gen2_screen import digest,resolve

SOURCES={
    "support16":("d2-AE-385","eb94ebc0bbf8fb339bd755e8f0c64ed7f43d953404c63f3f727521e18d69a7ff"),
    "dev16a1":("A-AE-2","10b2793b2e19c063f2fe1d653622bfb862d85dc26b5e8fa246c35ff6ceff4724"),
    "history16":("retain-WE-175","4aaf247c40fa4cb76199d83991e7b73e240d4cc667e4a99a490458537bf2c1bb"),
}


def plans(root):
    public=[]
    full=[]
    for trial,(name,pin) in SOURCES.items():
        plan=root/trial/"plans/d2.json"
        if digest(plan)!=pin:
            raise ValueError("changed source")
        group=[dict(c,gen2_loaded_side=True) for c in json.loads(plan.read_text())
               if c["name"]==c["gen2_screen"]+"-"+name]
        if len(group)!=7 or len({c["gen2_screen"] for c in group})!=7:
            raise ValueError("missing controls")
        base,=[c for c in group if c["gen2_screen"]=="base"]
        public.append(dict({k:v for k,v in base.items() if k!="gen2_screen"},name=name))
        full.extend(group)
    return public,full


def registered(work):
    public,rows=plans(work.parent)
    if (work.name!="side26" or public!=json.loads((work/"plans/public.json").read_text())
            or rows!=json.loads((work/"plans/d2.json").read_text())):
        raise ValueError("unregistered exposed cases")
    return resolve(work.parent/"arm16")
