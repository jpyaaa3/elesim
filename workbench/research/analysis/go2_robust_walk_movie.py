"""Real-time 25 fps montage of separate public evaluations of one frozen actor."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from . import go2_sequential_movie as replay
from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint

CASES = (("xf01","domain-6-WQ-active--dr"), ("xe01","xe01-3-xc01"),
         ("xe01","xe01-5-xc01"), ("xe01","xe01-1-xc01"), ("xf03","domain-3-WE-active--dr"))


def clip(root, job, name, actor):
    base = root/job
    if job == "cr02":
        require(name == "cr02-T11r1-D2-WQ--dr", "unregistered sequence")
        condition = name.removeprefix("cr02-").removesuffix("--dr")
        result, = [r for r in read(base/"checks/switch.json")["rows"] if r["condition"]==condition]
        score = result["scores"]["dr"]
    elif job == "xe01":
        score, = [r for r in read(base/"checks/assessment.json")["rows"]
                  if r["condition"] == name.split("-")[1] and r["role"]=="dr-1216201"]
    else:
        row, = [r for r in read(base/"checks/domains.json")["rows"]
                if r["condition"] == name.split("--")[0]]
        score = row["scores"]["dr"]
    file = checked_path(base, "results/"+name+".npz", score["sha256"])
    with np.load(file, allow_pickle=False) as z:
        case = json.loads(str(z["case"]))
        require(case["name"] == name and "ablate" not in case and "explore" not in case["robust"]
                and case["robust"]["sha256"] == actor == str(z["rl_checkpoint"])
                and str(z["plan_hash"]) == fingerprint(base/"plans"/(job+".json")), "wrong actor or plan")
        rows, links = z["rows"], list(z["links"])
        require(np.array_equal(rows[:,0],np.arange(len(rows))) and np.isfinite(rows).all()
                and np.any(z["robust_targets"][:,38:] != z["robust_targets"][:,26:38]), "no learned action")
        if job == "cr02":
            from .go2_compound_score import commanded
            require(case["switch"] == [[232,[.8,0.,0.]], [412,[.8,0.,.8]]] and case["n"]==612,
                    "unexpected command switch")
            expected = commanded(case,case["n"])
            until = min(len(rows),case["n"])
            np.testing.assert_array_equal(rows[:until,56:59],expected[:until])
            require(not rows[case["n"]:,56:59].any(), "release mismatch")
        states = rows[::4]
        if len(z["pos"]):
            pos = z["pos"]
            rot = Rotation.from_quat(z["quat"][:,:,[1,2,3,0]].reshape(-1,4)).as_matrix()
            rot = rot.reshape(len(pos),len(links),3,3)
            method = "recorded"
        else:
            arm = np.tile(z["arm0"], (len(rows),1))
            arm[:,:12] = z["e2_arm_truth"][:,:12]
            pos, rot = replay.fk(states,z["arm_joint_names"],arm[::4].T,links)
            method = "measured_fk_fixed_claws"
        np.testing.assert_allclose(pos[:,links.index("base")],states[:,1:4],atol=1.e-6,rtol=0)
        for j, leg in enumerate(("FL","FR","RL","RR")):
            i = links.index(leg+"_foot")
            centers = pos[:,i]+rot[:,i]@[-.002,0,0]
            np.testing.assert_allclose(centers,states[:,44+3*j:47+3*j],atol=2.e-6,rtol=0)
        order = [links.index(k) for k in replay.movie.model_links(replay.movie.MODEL)]
        info = dict(name=name, key=case["key"], actor=actor, source=fingerprint(file),
                    motion=method, frames=len(pos), request=rows[0,-3:].tolist(), stop=case["n"],
                    fault=str(z["fault"]), final_stand_ticks=int(rows[-100:,9].sum()),
                    peak_roll=float(abs(rows[:,4]).max()), peak_pitch=float(abs(rows[:,5]).max()))
        return pos[:,order], rot[:,order], gaussian_filter1d(states[:,1:4],2.,axis=0), info


def render(root, model, out, preview, continuous=False):
    replay.movie.MODEL = model
    names = replay.movie.model_links(model)
    actor = read(root/"xc01/checks/training.json")["stats"]["actor"]
    cases = (("cr02","cr02-T11r1-D2-WQ--dr"),) if continuous else CASES
    clips = [clip(root,*pair,actor) for pair in cases]
    mesh = replay.movie.mesh
    mesh.W,mesh.H = 1280,720
    gl = mesh.gl_context()
    gl.glMatrixMode(0x1701)
    gl.glScalef(mesh.ct.c_float(.87),mesh.ct.c_float(.87),mesh.ct.c_float(1.))
    gl.glMatrixMode(0x1700)
    objects = mesh.geometry(gl,model/"robot.urdf",names)
    objects = [(i,j,m,(.49,.51,.53) if ("node" in names[i] or names[i] in ("plate","housing","wedge")) else rgb)
               for i,j,m,rgb in objects]
    out.parent.mkdir(exist_ok=True,parents=True)
    if preview:
        frames = []
        for pos,rot,track,info in clips:
            print(info["key"], info["frames"],info["fault"],info["final_stand_ticks"])
            frames.append(np.hstack([cv2.resize(mesh.render(gl,objects,pos[k],rot[k],track[k]),
                                                (320,180)) for k in (0,48,-1)]))
        cv2.imwrite(str(out.with_suffix(".jpg")),np.vstack(frames))
        return
    cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1280x720","-r","25",
           "-i","-","-an","-c:v","libx264","-threads","4","-preset","veryfast","-crf","17",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
    frame = 0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for pos,rot,track,info in clips:
            info["start_s"] = frame/25.
            for xyz,mat,center in zip(pos,rot,track,strict=True):
                proc.stdin.write(mesh.render(gl,objects,xyz,mat,center).tobytes())
                frame += 1
            print(info["key"],frame,flush=True)
    require(proc.returncode == 0,"encoder failed")
    out.with_suffix(".json").write_text(json.dumps([c[-1] for c in clips],indent=2)+"\n")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--continuous",action="store_true")
    render(**vars(parser.parse_args()))
