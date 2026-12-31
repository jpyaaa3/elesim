"""Measure only the third braking update on identical public V2 walking prefixes."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_public_replicate import compare, GROUPS, TRAINING


def records(root,group,report):
    result = {}
    identifiers = {TRAINING[group][0]: "dr", TRAINING[group][1]: "nominal"}
    for j,batch in enumerate(GROUPS[group]):
        folder = root/batch
        manifest = folder/"plans"/(batch+".json")
        for c in read(manifest):
            if c.get("ablate") == "off":
                continue
            label = identifiers[Path(c["robust"]["path"]).stem]
            ident = "vc11-"+c["name"].split("-")[1] if j==0 else c["condition"]
            key = (ident,label)
            require(key not in result, "duplicate comparison")
            if j==0:
                scores = read(folder/"checks/assessment.json")["rows"]
                score, = [row for row in scores if row["condition"]==ident.split("-")[1]
                          and row["role"].startswith(label+"-")]
            else:
                scores = read(folder/"checks/domains.json")["rows"]
                score, = [row["scores"][label] for row in scores if row["condition"]==ident]
            path = checked_path(folder,"results/"+c["name"]+".npz",score["sha256"])
            row, = [row for row in report["rows"] if row["name"]==ident]
            require(c["robust"]["sha256"]==report["training"][group][label]["actor"],
                    "wrong staged policy")
            with np.load(path,allow_pickle=False) as z:
                require(str(z["rl_checkpoint"])==c["robust"]["sha256"] and
                        str(z["plan_hash"])==fingerprint(manifest) and
                        json.loads(str(z["case"]))==dict(c,boot=True),"different trial")
            result[key] = (c,path,row["scores"][label])
    require(len(result)==40, "need twenty cases per branch")
    return result


def response(a,b,n):
    """If a trial stops early it must have failed identically before the release."""
    require(len(a["write"])>=n and len(b["write"])>=n or
            len(a["write"])==len(b["write"]) and str(a["fault"])==str(b["fault"])!="",
            "unequal or missing approach")
    for field in ("rows","write","rl_clock","robust_feedback","robust_targets","rl_sensors",
                  "robust_phase","robust_policy_raw"):
        end = n+int(field=="rows")
        np.testing.assert_array_equal(a[field][:end],b[field][:end],err_msg=field)
    effect = contrast(a,b,role="off_decel",shared_weights=False)
    for key in ("first_request","first_write"):
        require(effect[key] is None or effect[key]>=n, "changed before stop")
    tick = effect["first_write"]
    if tick is None:
        for field in ("rows","write","fault"):
            np.testing.assert_array_equal(a[field],b[field])
    else:
        effect["phase"] = str(b["robust_phase"][tick])
    return effect


PARENT = {"refit":"brake-first", "phase1":"aligned", "phase2":"second",
          "settle1":"aligned", "settle2":"second"}


def verify_terminal(first,second,effect):
    """A changed proposal must originate in the settle head, even after slew limiting."""
    k=effect['first_request']
    if k is None:
        require(effect['first_write'] is None,'unattributed terminal write')
        return
    require(k%2==0,'proposal changed on a hold tick')
    values=[]
    for z in (first,second):
        require(z['robust_phase'][k]=='settle','new proposal before settlement')
        i=int(z['rl_index'][k//2,5])
        require(0<=i<len(z['rl_options']),'missing terminal choice')
        o=z['rl_options'][i]
        require(o[0]<=k and o[1]==5 and o[4]==1.,'wrong settlement channel or exploration')
        values.append(o)
    np.testing.assert_array_equal(values[0][7:],values[1][7:])
    require(values[0][0]==values[1][0] and {v[2] for v in values}=={0.,1.},
            'different decision time or unchanged action')


def verify_prefix(first,second,effect,predicted):
    baseline=first['robust_targets'][:,38:50]
    updated=second['robust_targets'][:,38:50]
    n=min(len(baseline),len(updated))
    changed=np.flatnonzero((baseline[:n]!=updated[:n]).any(1))
    target=int(changed[0]) if len(changed) else None
    require(target==predicted,'unexpected first changed joint target')
    motor=effect['first_write']
    require(motor is None or target is not None and motor>=target,
            'motor changed before joint target')
    return dict(target=target,write_delay=None if motor is None else motor-target,
                masked=target is not None and motor is None)


def audit(root,right="refit"):
    left=PARENT[right]
    a,b = (compare(root,k) for k in (left,right))
    for parent,child in zip(TRAINING[left][:2],TRAINING[right][:2],strict=True):
        report=read(root/child/'checks/training.json')
        source=read(root/parent/'checks/training.json')
        require(report['refit']['parent']==parent and
                report['refit']['from_sha256']==source['stats']['actor'],
                'unexpected parent of the third update')
    old,new = records(root,left,a),records(root,right,b)
    require(old.keys()==new.keys(), "unmatched evaluations")
    predictions={}
    if right!='refit':
        for role,job in zip(('dr','nominal'),TRAINING[right][:2],strict=True):
            report=read(root/job/'checks/target-prefix.json')
            require(report['group']==right and report['branch']==role
                    and report['actor']==b['training'][right][role]['actor']
                    and report['parent']==a['training'][left][role]['actor']
                    and len(report['rows'])==20,'unmatched prediction')
            for row in report['rows']:
                predictions[row['name'],role]=row
        require(predictions.keys()==old.keys(),'partial prediction')
    output = []
    for key in sorted(old):
        (x,p,s),(y,q,t) = old[key],new[key]
        def physical(c):
            return {k:v for k,v in c.items() if k not in ("name","robust")}
        require(physical(x)==physical(y), "changed environment")
        with np.load(p,allow_pickle=False) as first,np.load(q,allow_pickle=False) as second:
            original,current=dict(first),dict(second)
            effect = response(original,current,x.get("n",350))
            if predictions:
                prediction=predictions[key]
                require(prediction['sha']==fingerprint(p) and prediction['passed']==s['passed'],
                        'changed prefix evidence')
                effect['prediction']=verify_prefix(original,current,effect,prediction['first_target'])
            if right.startswith('settle'):
                verify_terminal(original,current,effect)
        output.append(dict(condition=key[0],branch=key[1],before=s,after=t,effect=effect,
                           hashes=[fingerprint(p),fingerprint(q)]))
    counts = {}
    for label in ("nominal","dr"):
        rows = [r for r in output if r["branch"]==label]
        require(len(rows)==20,"missing branch")
        counts[label] = dict(changed=sum(r["effect"]["first_write"] is not None for r in rows),
                             recovered=[r["condition"] for r in rows if r["after"]["passed"] and not r["before"]["passed"]],
                             lost=[r["condition"] for r in rows if r["before"]["passed"] and not r["after"]["passed"]])
    return dict(before=a["summary"],after=b["summary"],changes=counts,rows=output)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--group",choices=PARENT,default="refit")
    args=cli.parse_args()
    result = audit(args.root,args.group)
    (args.root/"checks"/(args.group+"-comparison.json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["changes"])
