"""The same JavaScript plant runs in the browser and headless studies."""
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[4]
LAB = ROOT / "workbench/research/experiments/arm_exploration"


def node(source):
    return subprocess.run(["node"], cwd=LAB, input=source, text=True,
                          capture_output=True, check=True, timeout=60).stdout


def test_model_assumptions_match_assembly():
    arm = ElementTree.parse(ROOT / "payload/data/models/assemblies/zed-mini/arm.physics.urdf")
    mass = {link.get("name"): float(link.find("inertial/mass").get("value"))
            for link in arm.findall("link")}
    assert all(mass[f"node{i}"] == .0866233367 for i in range(10))
    assert abs(sum(v for k, v in mass.items() if k != "plate") - 2.168) < .002
    for i in range(10):
        joint = next(
            j for j in arm.findall("joint") if j.find("parent").get("link") == f"node{i}")
        assert float(joint.find("origin").get("xyz").split()[0]) == .05


def test_contact_and_rearm():
    node("""
    const assert=require("assert"), {Rig,tip,Breaker}=require("./model");
    const run=(a,n,b,l)=>{for(let i=0;i<n;i++)a.step(b,l)};
    const a=new Rig("blocked");
    run(a,4200,1,1);assert(a.guard.blocked);
    const x=a.base, q=a.q[0];
    run(a,500,1,0);assert(a.guard.blocked);assert(Math.abs(x-a.base)<.001);
    run(a,500,1,-1);assert(a.q[0]<q-.01);assert(a.guard.blocked);
    run(a,300,-1,0);assert(a.base<x-.005);assert(!a.guard.blocked);
    const y=a.base;run(a,140,1,0);assert(a.base>y);
    const b=new Rig("offset");run(b,3800,1,1);
    assert(!b.guard.blocked&&b.wall>0&&b.goal[2]===0&&b.q[2]>.01);
    const error=b.q[2];run(b,4800,-1,-1);assert(Math.abs(b.q[2])<error/3);
    const c=new Rig("curve");run(c,4200,1,1);c.exit();run(c,2000,1,1);
    assert.strictEqual(c.mode,"normal");assert.strictEqual(c.mix,0);
    assert(c.goal[2]>.01);c.enter();run(c,650,0,0);assert.strictEqual(c.mode,"explore");
    const g=new Breaker();g.sample(1,1,null);assert.deepStrictEqual(g.allow(1,1),[0,0]);
    assert.deepStrictEqual(g.allow(-1,-1),[0,0]);
    """)


def test_study():
    study = json.loads(node('console.log(JSON.stringify(require("./study").study()))'))
    assert len(study["axes"]) == 60
    assert len(study["pipes"]) == 160
    straight = [p for p in study["pipes"] if p["scene"] == "straight" and p["drive"] == "both"]
    assert all(p["reached"] and not p["blocked"] for p in straight)
    for p in study["pipes"]:
        if p["contact"]:
            assert p["delayMs"] is not None and p["delayMs"] < 500
        elif p["blocked"]:
            assert "unrestrictedDepthMm" in p
    assert study["frontContact"]["cases"] > 0
    assert study["frontContact"]["misses"] == 0
    assert study["frontContact"]["lostMoreThan10mm"] > 0


def test_panel_input_and_stop():
    node("""
    const fs=require('fs'),vm=require('vm'),assert=require('assert');
    const dom={motor:{value:'probe'},scene:{value:'blocked'},roll:{value:'90'},drag:{value:'1'},wall:{value:'16000'}};
    const buttons=['w','s','i','k'].map(key=>({dataset:{key},classList:{toggle(){}},setPointerCapture(){}}));
    const html=fs.readFileSync('index.html','utf8');
    const document={getElementById(id){
        assert(html.includes('id="'+id+'"'));return dom[id]||(dom[id]={});
      },querySelectorAll:()=>buttons,querySelector:()=>({getContext(){
        return new Proxy({measureText:s=>({width:s.length*12})},{get(o,k){return o[k]||(()=>{})}});
      }})};
    let next,time=0;
    const ctx=vm.createContext({document,window:{},performance:{now:()=>0},requestAnimationFrame:f=>next=f});
    for(const name of ['model','xm540','view3d','panel'])vm.runInContext(fs.readFileSync(name+'.js','utf8'),ctx);
    const key=k=>ctx.window.onkeydown({key:k,preventDefault(){}});
    const frames=n=>{while(n--)next(time+=20)};
    key('w');key('i');frames(180);
    assert(dom.status.textContent.includes('정체'));
    key('s');frames(5);ctx.window.onkeyup({key:'s'});frames(5);
    assert(dom.status.textContent.includes('정체'));
    ctx.window.onblur();frames(10);assert(dom.status.textContent.includes('정지'));
    dom.reset.onclick();buttons[2].onpointerdown({pointerId:1});frames(20);
    buttons[2].onpointerup();frames(20);
    assert(vm.runInContext('rig.q[0]>.09 && rig.base<.002',ctx));
    dom.exit.onclick();frames(100);assert(vm.runInContext('rig.mode==="normal"',ctx));
    dom.demo.onclick();frames(160);
    assert(vm.runInContext('still && rig.guard.blocked',ctx));
    const n=vm.runInContext('rig.n',ctx);
    for(const k of ['top','side','close','iso']){dom[k].onclick();frames(2)}
    assert.strictEqual(vm.runInContext('rig.n',ctx),n);
    key('k');frames(20);assert(vm.runInContext('!still && !rig.guard.blocked',ctx));
    dom.pulse.onclick();frames(185);assert(dom.status.textContent.includes("0.364"));
    dom.motor.value="lowerP";dom.pulse.onclick();frames(185);
    assert(dom.status.textContent.includes("29.52"));
    """)


def test_virtual_xm540_registers_and_release():
    node("""
    const assert=require('assert'),x=require('./xm540'),{release}=require('./xm_study');
    assert.strictEqual(x.cap,1486);
    for(const [i,[p,d]] of x.probe.entries()){
      assert(p>0 && p<x.normal[i][0]);
      assert.strictEqual(x.profiles.lowerP[i][1],x.normal[i][1]);
      assert(d>x.normal[i][1]);
    }
    const {Rig}=require('./model'),a=new Rig();
    a.drive=new x.Drive(a.q);
    for(let j=0;j<3000;j++){
      a.step(1,1);
      for(const m of a.drive.motors){
        assert(Math.abs(m.requested)<=1486 && Number.isInteger(m.requested));
        assert(Number.isInteger(m.encoder) && m.encoder>=0 && m.encoder<4096);
        assert(Math.abs(m.rate)<=m.vmax);
      }
    }
    for(const load of [2,5,10]){
      const ref=release(x.normal,load,1),p=release(x.profiles.lowerP,load,1),pd=release(x.probe,load,1);
      assert(pd.loaded[1]>pd.loaded[0] && pd.loaded[0]>0);
      assert(pd.speed<ref.speed && pd.speed<p.speed && pd.overshootMm<p.overshootMm);
      assert(pd.settleMs!==null && pd.settleMs<250);
    }
    """)


def test_gravity_current_and_compliance_caps():
    rows = json.loads(subprocess.check_output(["node", "gravity_study.js"], cwd=LAB, timeout=60))
    upright, side = rows[0], rows[-1]
    assert upright["straight"][2] < 0 and upright["straight"][3] > 0
    assert side["straight"][2:] == [0, 0]
    assert side["curved"][1] > 0
    for row in rows:
        for load in ([1] * 4, rows[0]["trials"][10]["loadFactor"]):
            tests = [x for x in row["trials"] if x["loadFactor"] == load
                     and x["tipN"] == 0 and x["scale"] == 1]
            caps = {x["limit"]: x for x in tests if x["ff"] == 0}
            assert all(not any(v["clipped"]) for v in caps.values())
            assert len({v["end"] for v in caps.values()}) == 1
            ideal = next(x for x in tests if x["ff"] == 1)
            assert ideal["end"] <= caps[4]["end"]


def test_mode5_goal_offset_preserves_external_compliance():
    rows = json.loads(node('require("./offset_study")'))
    for load in ("nominal", "heavy"):
        for roll in (0, 45, 90):
            for force in (-5, 5):
                modes = {r["mode"]: r for r in rows if r["roll"] == roll and r["load"] == load
                         and r["force"] == force and r["scale"] == r["estimate"] == 1}
                fixed = modes["fixed"]
                assert abs(fixed["base"]) < 6
                assert fixed["deflection"] * force > 0
                assert abs(fixed["deflection"]) > 3 * abs(modes["normal"]["deflection"])
                assert fixed["t90ms"] and fixed["t90ms"] <= 2000
                assert fixed["clipped"] == 0
                if roll == 90:
                    assert fixed["offset"] == [0, 0]
                else:
                    assert abs(modes["off"]["base"]) > abs(fixed["base"])
    assert next(r for r in rows if r["estimate"] == "urdf")["base"] > 100
