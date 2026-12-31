"""Render two or three matched post-freeze trials using the archived 100 Hz link poses."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from . import go2_compound_movie as movie
from .go2_compound_audit import fingerprint
from .go2_compound_transitions import write_table
from .go2_repair_audit import match


def render(paths,labels,out):
    if len(paths)!=len(labels) or len(paths) not in (2,3) or len(set(paths))!=len(paths):
        raise ValueError('Use a label for each path')
    if not all(1<=len(label)<=23 for label in labels):
        raise ValueError('Choose short panel titles')
    mesh=movie.mesh
    names=movie.model_links(movie.MODEL)
    trials=[movie.Trial.read(f,names) for f in paths]
    for other in trials[1:]:
        if (not match(paths[0],other.path) or
            other.case['condition']!=trials[0].case['condition']):
            raise ValueError('Different start, plant, timeline or request')
    mesh.W,mesh.H=movie.W,movie.H
    gl=mesh.gl_context()
    gl.glMatrixMode(0x1701)
    gl.glScalef(mesh.ct.c_float(.86),mesh.ct.c_float(.86),mesh.ct.c_float(1.))
    gl.glMatrixMode(0x1700)
    objects=mesh.geometry(gl,movie.MODEL/'robot.urdf',names)
    objects=[(i,b,m,(.53,.56,.59) if names[i].startswith(('plate','housing','wedge','node')) else c)
             for i,b,m,c in objects]
    frames=max(t.frames for t in trials)
    width=movie.W*len(trials)
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_suffix('.partial.mp4')
    command=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
             '-s',f'{width}x{movie.HEIGHT}','-r','25','-i','-','-an','-vcodec','libx264',
             '-preset','veryfast','-crf','17','-threads','2','-pix_fmt','yuv420p',
             '-movflags','+faststart',str(temp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for k in range(frames):
            panels=[]
            for i,t in enumerate(trials):
                card=movie.panel(gl,objects,t,i,k,max(1,(frames-1)*4))
                card[:45,2:315]=movie.INK
                movie.label(card,labels[i],18,33,movie.COLORS[i],.64,2)
                panels.append(card)
            encoder.stdin.write(np.hstack(panels).tobytes())
    if encoder.returncode:
        raise RuntimeError('Video encoding failed')
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
                     '-show_entries','stream=width,height,r_frame_rate,nb_read_frames',
                     '-of','json',str(temp)]))['streams'][0]
    if (meta['width'],meta['height'],meta['r_frame_rate'],int(meta['nb_read_frames']))!=(
            width,movie.HEIGHT,'25/1',frames):
        raise ValueError(meta)
    temp.replace(out)
    h=fingerprint(out)
    write_table(out.with_suffix('.csv'),[dict(t.summary,label=label,sha256=fingerprint(t.path),
                                             movie_sha256=h) for label,t in zip(labels,trials)])
    print(out,meta)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--labels',nargs='+',required=True)
    render(**vars(parser.parse_args()))
