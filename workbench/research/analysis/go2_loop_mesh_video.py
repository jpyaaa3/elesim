"""Render recorded Genesis link poses with the assembly's URDF visual meshes via EGL."""
import argparse
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

W,H=600,305
PERIOD=24
FPS=25
ROW_HEIGHT=420
MEAN_COLOR=(23,106,182)
NET_COLOR=(172,102,42)
MIN_KNEE_CM=15.


@dataclass
class Replay:
    states: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    links: list[str]
    entries: np.ndarray
    mean_yaw: np.ndarray
    net_yaw: np.ndarray
    ends: np.ndarray
    fallen: np.ndarray
    gaps: np.ndarray | None
    impacts: np.ndarray | None
    knee_sole: np.ndarray | None
    knee_floor: np.ndarray | None
    backward_m: np.ndarray
    lateral_m: np.ndarray
    idle_ticks: np.ndarray | None
    heading: np.ndarray | None = None

    @classmethod
    def load(cls,path):
        with np.load(path) as trace:
            states=trace['state']
            quat=trace['quat']
            rotations=Rotation.from_quat(quat[..., [1,2,3,0]].reshape(-1,4)).as_matrix()
            rotations=rotations.reshape(*quat.shape[:-1],3,3)
            w,x,y,z=states[:,:,3:7].transpose(2,0,1)
            yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=0)
            yaw=np.degrees(yaw-trace['heading'])
            samples,lanes=yaw.shape
            cycles=(samples-1)//PERIOD
            complete=yaw[:cycles*PERIOD+1]
            mean_yaw=complete[1:].reshape(cycles,PERIOD,lanes).mean(1)
            net_yaw=np.diff(complete[::PERIOD],axis=0)
            fall=(states[:,:,2]<.15)|(1-2*(x*x+y*y)<=.5)
            ends=np.where(fall.any(0),fall.argmax(0),samples-1)
            gaps=trace['gap_m'][...,:2] if 'gap_m' in trace else None
            impacts=trace['nonfoot_force_n'] if 'nonfoot_force_n' in trace else None
            knee_sole=trace.get('knee_sole_m')
            knee_floor=trace.get('knee_center_floor_m')
            if gaps is not None and gaps.shape!=(2*(samples-1),lanes,2):
                raise ValueError('Expected 100 Hz shaft clearance samples for both front legs')
            if (knee_sole is None) != (knee_floor is None):
                raise ValueError('Expected both knee centre height streams')
            for stream in (knee_sole,knee_floor):
                if stream is not None and stream.shape!=(1+2*(samples-1),lanes,2):
                    raise ValueError('Expected initial and 100 Hz knee centre heights for both front legs')
            if impacts is not None and impacts.shape!=(2*(samples-1),lanes):
                raise ValueError('Expected 100 Hz peak non-foot force samples')
            delta=states[:,:,:2]-states[:1,:,:2]
            heading=trace['heading']
            backward=-(delta[:,:,0]*np.cos(heading)+delta[:,:,1]*np.sin(heading))
            lateral=delta[:,:,1]*np.cos(heading)-delta[:,:,0]*np.sin(heading)
            return cls(states,trace['pos'],rotations,list(trace['links']),trace['entries'],
                       mean_yaw,net_yaw,ends,fall.any(0),gaps,impacts,knee_sole,knee_floor,
                       backward,lateral,trace.get('idle_ticks'),heading)

    @property
    def cycles(self):
        return len(self.mean_yaw)

    def complete_cycles(self,lane):
        return max(0,(self.ends[lane]-int(self.fallen[lane]))//PERIOD)


def gl_context():
    os.environ.setdefault('EGL_PLATFORM','surfaceless')
    egl=ct.CDLL('libEGL.so.1')
    gl=ct.CDLL('libGL.so.1')
    ptr=ct.c_void_p
    for name in ('eglGetDisplay','eglCreateContext','eglCreatePbufferSurface'):
        getattr(egl,name).restype=ptr
    display=ptr(egl.eglGetDisplay(0))
    assert egl.eglInitialize(display,None,None) and egl.eglBindAPI(0x30A2)
    def attrs(*xs): return (ct.c_int*(len(xs)+1))(*xs,0x3038)
    config=ptr()
    n=ct.c_int()
    assert egl.eglChooseConfig(display,attrs(0x3033,1,0x3040,8,0x3024,8,0x3023,8,0x3022,8,0x3025,24),
                               ct.byref(config),1,ct.byref(n)) and n.value
    surface=ptr(egl.eglCreatePbufferSurface(display,config,attrs(0x3057,W,0x3056,H)))
    ctx=ptr(egl.eglCreateContext(display,config,None,attrs()))
    assert egl.eglMakeCurrent(display,surface,surface,ctx)
    gl.glFrustum.argtypes=[ct.c_double]*6
    for name,k in [('glColor3f',3),('glClearColor',4),('glVertex3f',3)]:
        getattr(gl,name).argtypes=[ct.c_float]*k
    gl.glViewport(0,0,W,H);gl.glEnable(0x0B71);gl.glEnable(0x0BA1)
    gl.glMatrixMode(0x1701);gl.glLoadIdentity()
    h=.06*np.tan(np.deg2rad(17))
    gl.glFrustum(-h*W/H,h*W/H,-h,h,.06,50.)
    gl.glMatrixMode(0x1700)
    return gl


def pointer(a):
    return ct.c_void_p(a.ctypes.data)


def matrix(gl,method,m):
    getattr(gl,method)(pointer(np.ascontiguousarray(m.T,dtype=np.float64)))


@lru_cache(None)
def mesh(path):
    if path.suffix=='.dae':
        root=ET.parse(path)
        src=root.find('.//{*}vertices/{*}input').get('source')[1:]
        points=root.find(f".//{{*}}source[@id='{src}']/{{*}}float_array")
        vertices=np.fromstring(points.text,sep=' ').reshape(-1,3)
        tri=root.find('.//{*}triangles')
        inputs=tri.findall('{*}input')
        stride=max(int(i.get('offset','0')) for i in inputs)+1
        offset=next(int(i.get('offset','0')) for i in inputs if i.get('semantic')=='VERTEX')
        faces=np.fromstring(tri.find('{*}p').text,sep=' ',dtype=int).reshape(-1,stride)[:,offset].reshape(-1,3)
    else:
        vertices,faces=[],[]
        for line in path.read_text().splitlines():
            tok=line.split()
            if tok[:1]==['v']:vertices.append(list(map(float,tok[1:4])))
            if tok[:1]==['f']:
                idx=[int(k.split('/')[0])-1 for k in tok[1:]]
                faces.extend([idx[0],idx[i],idx[i+1]] for i in range(1,len(idx)-1))
        vertices,faces=np.asarray(vertices),np.asarray(faces)
    normal=np.zeros_like(vertices)
    fn=np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]])
    for col in faces.T:np.add.at(normal,col,fn)
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    return tuple(np.ascontiguousarray(v,dtype=k) for v,k in ((vertices,'f'),(normal,'f'),(faces,'uint32')))


def geometry(gl,urdf,names):
    objects=[]
    for link in ET.parse(urdf).findall('link'):
        for visual in link.findall('visual'):
            item=visual.find('geometry/mesh')
            if item is None:continue
            name=link.get('name'); index=names.index(name)
            path=urdf.parent/item.get('filename')
            v,n,f=mesh(path)
            origin=visual.find('origin')
            m=np.eye(4)
            if origin is not None:
                m[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
                m[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            m[:3,:3]*=np.fromstring(item.get('scale','1 1 1'),sep=' ')
            ident=gl.glGenLists(1)
            gl.glEnableClientState(0x8074);gl.glEnableClientState(0x8075)
            gl.glVertexPointer(3,0x1406,0,pointer(v));gl.glNormalPointer(0x1406,0,pointer(n))
            gl.glNewList(ident,0x1300);gl.glDrawElements(4,f.size,0x1405,pointer(f));gl.glEndList()
            shade=(.73,.75,.76) if name=='base' or 'thigh' in name else (.26,.31,.34)
            if path.suffix=='.obj':shade=(.65,.50,.33) if 'node' in name else (.43,.46,.46)
            objects.append((index,ident,m,shade))
    return objects


def render(gl,objects,pos,rot,ref,corridor=None,*,floor_patch=None):
    gl.glClearColor(.88,.91,.93,1.);gl.glClear(0x4100)
    target=ref.copy();target[2]=.36
    eye=target+1.24*np.array([.76,-1.20,.49])
    back=(eye-target)/np.linalg.norm(eye-target)
    right=np.cross([0,0,1],back);right/=np.linalg.norm(right)
    view=np.eye(4);view[:3,:3]=np.array([right,np.cross(back,right),back]);view[:3,3]=-view[:3,:3]@eye
    matrix(gl,'glLoadMatrixd',view)
    gl.glDisable(0x0B50);gl.glColor3f(.85,.87,.86);gl.glBegin(7)
    for x,y in [(-28,-28),(28,-28),(28,28),(-28,28)]:gl.glVertex3f(x,y,0.)
    gl.glEnd()
    if floor_patch is not None:
        gl.glColor3f(.65, .77, .84)
        gl.glBegin(7)
        for x, y in floor_patch:
            gl.glVertex3f(x, y, .0005)
        gl.glEnd()
    gl.glColor3f(.72,.76,.76);gl.glBegin(1)
    cx,cy=np.floor(ref[:2])
    for u in np.arange(-4.,4.25,.25):
        for x,y in [(cx+u,cy-4),(cx+u,cy+4),(cx-4,cy+u),(cx+4,cy+u)]:gl.glVertex3f(x,y,.001)
    gl.glEnd()
    if corridor is not None:
        origin, heading, width = corridor
        direction = np.array([np.cos(heading), np.sin(heading)])
        normal = np.array([-direction[1], direction[0]])
        gl.glBegin(1)
        for offset in (-width, 0., width):
            gl.glColor3f(*((.12,.42,.67) if offset == 0 else (.76,.31,.12)))
            for along in (-18., 2.):
                point = origin + offset*normal + along*direction
                gl.glVertex3f(*point, .005)
        gl.glEnd()
    trans=np.tile(np.eye(4),(len(pos),1,1));trans[:,:3,:3]=rot;trans[:,:3,3]=pos
    shadow=np.eye(4);shadow[:3,2]=[-.34,.25,0];shadow[2,3]=.002
    light=(ct.c_float*4)(.5,-.65,1.,0)
    gl.glLightfv(0x4000,0x1203,light)
    for show in (False,True):
        if show:
            gl.glEnable(0x0B50);gl.glEnable(0x4000);gl.glEnable(0x0B57)
        else:gl.glColor3f(.63,.68,.68)
        for i,ident,origin,shade in objects:
            m=trans[i]@origin
            matrix(gl,'glLoadMatrixd',view@(m if show else shadow@m))
            if show:gl.glColor3f(*shade)
            gl.glCallList(ident)
    frame=np.empty((H,W,3),np.uint8);gl.glPixelStorei(0x0D05,1)
    gl.glReadPixels(0,0,W,H,0x80E0,0x1401,pointer(frame))
    return frame[::-1]


def label(img,text,xy,size=.55,color=(55,47,37)):
    cv2.putText(img,text,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def draw_path(img,replay,lane,tick,corner,limits):
    """Show progress and signed sideways displacement in the commanded heading frame."""
    left,top=corner
    distance,side_limit=limits
    cv2.rectangle(img,(left,top),(left+166,top+87),(246,247,242),-1)
    label(img,f'Side  {replay.lateral_m[tick,lane]:+.2f} m',(left+7,top+16),.47)
    x=left+30+123*replay.backward_m[:tick+1,lane]/distance
    y=top+46-19*replay.lateral_m[:tick+1,lane]/side_limit
    for sign in (1,0,-1):
        row=top+46-sign*19
        color=(168,169,166) if sign==0 else (216,217,211)
        cv2.line(img,(left+30,row),(left+153,row),color,1)
        if sign:
            label(img,f'{sign*side_limit:+g}',(left+2,row+4),.32)
    points=np.rint(np.column_stack((x,y))).astype(np.int32)
    cv2.polylines(img,[points],False,MEAN_COLOR,2,cv2.LINE_AA)
    cv2.circle(img,tuple(points[-1]),3,MEAN_COLOR,-1,cv2.LINE_AA)
    label(img,'0',(left+28,top+80),.34)
    label(img,f'{distance:g} m back',(left+97,top+80),.35)


def draw_panel(img,gl,objects,replay,lane,tick,xy,title,chart_limit,cycles,min_gap_mm,path_limits=None,corridor_m=None):
    left,top=xy
    i=min(tick,replay.ends[lane])
    corridor = (replay.states[0,lane,:2],replay.heading[lane],corridor_m) if corridor_m else None
    img[top:top+H,left:left+W]=render(gl,objects,replay.positions[i,lane],replay.rotations[i,lane],
                                      replay.states[i,lane,:3],corridor)
    source_lane,entry_tick=replay.entries[lane]
    entry=f'Source {int(source_lane)+1} / tick {entry_tick}' if replay.knee_sole is not None else f'Entry {entry_tick*.02:.2f} s'
    if replay.idle_ticks is not None:
        entry=f'Source {int(source_lane)+1} / idle {int(replay.idle_ticks[lane])}'
    label(img,f'{title}  |  {entry}' if title else entry,(left+14,top+27),.65)
    if path_limits is not None:
        draw_path(img,replay,lane,i,(left+W-173,top+H-94),path_limits)
    if replay.fallen[lane] and tick>=replay.ends[lane]:
        label(img,'Fall threshold - paused',(left+337,top+27),.58,(35,55,185))
    count=min(i//PERIOD,replay.complete_cycles(lane))
    readings=(('Mean yaw',replay.mean_yaw,MEAN_COLOR),('Net yaw',replay.net_yaw,NET_COLOR))
    graph_left=left+310
    graph_width=271
    graph_center=top+358
    for degree in (-chart_limit,0,chart_limit):
        offset=round(35*degree/chart_limit)
        cy=graph_center-offset
        cv2.line(img,(graph_left,cy),(left+581,cy),(179,180,180),1)
        label(img,f'{degree:g}',(graph_left-29,cy+4),.39)
    for row,(name,series,color) in enumerate(readings):
        value=f'{series[count-1,lane]:+.2f} deg' if count else '--'
        label(img,f'{name}  {value}',(left+14,top+324+row*23),.55,color)
        for k in range(count):
            y=round(graph_center-35*series[k,lane]/chart_limit)
            x0=round(graph_left+graph_width*k/cycles)
            x1=round(graph_left+graph_width*(k+1)/cycles)
            cv2.line(img,(x0,y),(x1,y),color,3,cv2.LINE_AA)
    label(img,'1',(graph_left,top+410),.40)
    label(img,str(cycles),(left+568,top+410),.40)
    if replay.knee_sole is not None:
        # Include t=0 and all four physics samples between successive video
        # frames. A brief drop below the floor stays visible through the end.
        for row,(name,heights) in enumerate((('Knee to sole',replay.knee_sole),
                                             ('Knee to floor',replay.knee_floor))):
            fl,fr=100.*heights[:2*i+1,lane].min(axis=0)
            color=(35,55,185) if min(fl,fr)<MIN_KNEE_CM else (71,106,47)
            label(img,f'{name}  {fl:.2f} / {fr:.2f} cm',(left+14,top+369+20*row),.47,color)
    elif replay.gaps is not None and i:
        # Report the worst gap across the last completed cycle, including 100 Hz samples
        # skipped by the 25 Hz video. Use the running partial cycle until the first completion.
        end=2*count*PERIOD if count else 2*i
        start=2*(count-1)*PERIOD if count else 0
        fl,fr=1000*replay.gaps[start:end,lane].min(0)
        gap_color=(35,55,185) if min(fl,fr)<min_gap_mm else (71,106,47)
        label(img,f'Shaft gap  {fl:+.0f} / {fr:+.0f} mm',(left+14,top+371),.51,gap_color)
    if replay.impacts is not None:
        samples=replay.impacts[:2*i,lane]
        hits=(samples>1.).sum()
        peak=samples.max() if len(samples) else 0.
        info=f'Non-foot  {hits} samples'
        if hits:
            info+=f'  /  {peak:.0f} N'
        impact_y=409 if replay.knee_sole is not None else 394
        label(img,info,(left+14,top+impact_y),.48,(35,55,185) if hits else (71,106,47))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('trace','urdf','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--reference',type=Path,help='Show this before trace in the left column')
    parser.add_argument('--untrained',type=Path,help='Add the matched untrained launch as a middle column')
    parser.add_argument('--corridor-m',type=float,help='Draw the command line and its two corridor boundaries on the ground')
    parser.add_argument('--reference-label',default='Before')
    parser.add_argument('--handoff-tick',type=int,help='Mark the startup-to-cruise handoff on the candidate panels')
    parser.add_argument('--candidate-label',default='After',help='Heading for the right column in a comparison')
    parser.add_argument('--lanes',nargs='+',type=int,help='Zero-based entry indexes to render')
    parser.add_argument('--show-path',action='store_true',help='Show the backward path and signed lateral travel')
    parser.add_argument('--min-gap-mm',type=float,default=20.,help='Target minimum legacy shaft clearance')
    args=parser.parse_args()
    candidate=Replay.load(args.trace)
    lane_count=len(candidate.entries)
    if args.untrained and not args.reference:
        parser.error('The three-column comparison requires a reference')
    replays=[(candidate,args.candidate_label)]
    if args.reference:
        replays.insert(0,(Replay.load(args.reference),args.reference_label))
        if args.untrained:
            replays.insert(1,(Replay.load(args.untrained),'Untrained launch'))
        for replay,_ in replays[:-1]:
            if (replay.links!=candidate.links or not np.array_equal(replay.entries,candidate.entries)
                    or replay.cycles!=candidate.cycles or (args.untrained and not np.array_equal(replay.states[0],candidate.states[0]))):
                parser.error('All traces must use the same model, initial state and cycle count')
        lanes=args.lanes or [0,lane_count//2]
        panels=[(take,lane,title) for lane in lanes for take,title in replays]
    else:
        lanes=args.lanes or list(range(lane_count))
        panels=[(candidate,lane,'') for lane in lanes]
    columns=max(2,len(replays))
    if not lanes or any(lane<0 or lane>=lane_count for lane in lanes):
        parser.error('Invalid lane index')
    rows=(len(panels)+columns-1)//columns
    cycles=candidate.cycles
    if not cycles:
        parser.error('Trace must contain at least one complete time window')
    height=80+ROW_HEIGHT*rows
    extremes=[max(abs(series[:replay.complete_cycles(lane),lane]),default=0.)
              for replay,lane,_ in panels for series in (replay.mean_yaw,replay.net_yaw)]
    chart_limit=max(2.,np.ceil(max(extremes)))
    path_limits=None
    if args.show_path:
        # Use all recorded starts for consistent map axes across separately rendered clips.
        paths=[(r.backward_m[:end+1,lane],r.lateral_m[:end+1,lane])
               for r,_ in replays for lane,end in enumerate(r.ends)]
        path_limits=(max(1.,np.ceil(max(x.max() for x,_ in paths))),
                     max(.5,np.ceil(2*max(abs(y).max() for _,y in paths))*.5))
    gl=gl_context()
    objects=geometry(gl,args.urdf,candidate.links)
    writer=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24',
        '-s',f'{columns*W}x{height}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(args.output)],stdin=subprocess.PIPE)
    try:
        for tick in range(0,cycles*PERIOD+1,2):
            img=np.full((height,columns*W,3),245,np.uint8)
            label(img,'Go2  /  Home backward  /  Mirrored half-stride',(18,27),.78)
            label(img,f'{tick*.02:5.2f} s   |   {tick//PERIOD} / {cycles} cycles',(880,27),.65)
            for panel,(replay,lane,title) in enumerate(panels):
                xy=(W*(panel%columns),42+ROW_HEIGHT*(panel//columns))
                if args.handoff_tick is not None and (replay is candidate or title=='Untrained launch'):
                    if tick >= args.handoff_tick:
                        title += ' -> #28'
                draw_panel(img,gl,objects,replay,lane,tick,xy,title,chart_limit,cycles,args.min_gap_mm,path_limits,args.corridor_m)
            legends=[]
            if args.corridor_m:
                label(img,f'Ground: blue target / orange +/-{100*args.corridor_m:g} cm',(530,27),.50)
            if any(replay.knee_sole is not None for replay,_,_ in panels):
                legends.append(f'Front knee centres, FL / FR minima since entry ({MIN_KNEE_CM:g} cm limit).')
            if any(replay.knee_sole is None and replay.gaps is not None for replay,_,_ in panels):
                legends.append(f'Shaft gap, FL / FR cycle minima above sole or floor ({args.min_gap_mm:g} mm target).')
            if any(replay.impacts is not None for replay,_,_ in panels):
                legends.append('Non-foot samples above 1 N since entry.')
            if len(legends)==3:
                label(img,legends.pop(0),(18,height-28),.49)
            label(img,'   '.join(legends),(18,height-10),.49)
            if tick==cycles*PERIOD:
                cv2.imwrite(str(args.output.with_suffix('.jpg')),img)
            writer.stdin.write(img.tobytes())
    finally:
        writer.stdin.close()
        status=writer.wait()
    if status:
        raise RuntimeError('ffmpeg failed')


if __name__=='__main__':
    main()
