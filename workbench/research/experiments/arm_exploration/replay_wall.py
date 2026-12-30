"""Render actual Genesis poses using the URDF OBJ meshes and sampled contact forces."""
from pathlib import Path
import json,subprocess,xml.etree.ElementTree as ET
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[4]
out=ROOT/'workbench/evidence/generated/arm-exploration'
model=ROOT/'payload/data/models/assemblies/zed-mini'
data=json.loads((out/'genesis-wall.json').read_text())
frames=data['frames']
def mesh(path):
    lines=(model/path).read_text().splitlines()
    v=np.array([list(map(float,l.split()[1:4])) for l in lines if l.startswith('v ')])
    f=np.array([[int(s.split('/')[0])-1 for s in l.split()[1:]] for l in lines if l.startswith('f ')])
    return v,f
links=ET.parse(model/'arm.physics.urdf')
meshes=[mesh(links.find(f"link[@name='{name}']/visual/geometry/mesh").get('filename')) for name in data['names']]
W,H=1280,720
teal=(191,203,53);blue=(249,159,87);gold=(67,176,252);text=(239,236,226);muted=(179,160,138)
def label(im,s,x,y,c=text,k=.65):
    cv.putText(im,s,(int(x),int(y)),cv.FONT_HERSHEY_SIMPLEX,k,c,1 if k<.85 else 2,cv.LINE_AA)
def draw(i):
    r=frames[i];im=np.full((H,W,3),(30,22,15),np.uint8)
    wall=1140
    for x in range(wall,0,-72):cv.line(im,(x,108),(x,514),(47,36,26))
    for y in range(130,510,72):cv.line(im,(0,y),(wall,y),(47,36,26))
    cv.rectangle(im,(wall,107),(W,514),(55,44,35),-1)
    for y in range(110,505,13):cv.line(im,(wall,y),(wall+16,y-10),(91,74,56))
    cv.line(im,(wall,107),(wall,514),gold if r['N']>.01 else muted,3)
    label(im,'WALL',1176,165,muted)
    quats=np.array(r['quat'])[:,[1,2,3,0]]
    R=Rotation.from_quat(quats).as_matrix()
    for j in [0,1,2,13,16,14,15,*range(3,13)]:
        v,f=meshes[j]
        pts=(v@R[j].T+r['pos'][j])
        pts[:,0]=(pts[:,0]-data['wall'])*1310+wall
        pts[:,1]=452-pts[:,1]*1310
        pts[:,2]*=1440
        tri=pts[f]
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        c=teal if 8<=j<=12 else blue if 3<=j<=7 else (126,112,92) if j==0 else (223,212,193)
        cols=(np.array(c)[None,:]*(.44+.55*np.abs(n@[-.2,-.32,.91])/(np.linalg.norm(n,axis=1)+1e-10))[:,None]).astype(int).tolist()
        xy=np.rint(tri[:,:,:2]).astype(np.int32)
        for k in np.argsort(tri[:,:,2].mean(1)):
            if n[k,2]<0:cv.fillConvexPoly(im,xy[k],cols[k],cv.LINE_AA)
    im[:106]=(30,22,15);im[516:]=(30,22,15)
    label(im,'GENESIS   /   B     +     WALL CONTACT',32,42,text,.9)
    label(im,'ZED Mini arm     /     Roll 90 deg     /     Top view     /     1x time',32,80,muted)
    label(im,f"{r['t']:05.2f} s",1090,45,text,.85)
    label(im,'BEND 1    %.1f deg'%r['ab'][0],32,554,blue,.72)
    label(im,'BEND 2    %.1f deg'%r['ab'][1],328,554,teal,.72)
    label(im,'LINEAR    +%.1f mm'%((r['q'][0]+.115)*1000),625,554,text,.72)
    label(im,'WALL    %.2f N'%r['N'],980,554,gold,.72)
    for j,s in enumerate(['Bend 1','Bend 2','Wall force']):
        line=[fr['ab'][j] if j<2 else fr['N'] for fr in frames]
        y=673-78*np.array(line)/(60 if j<2 else 50)
        xy=np.column_stack((np.linspace(40,1240,len(y)),y)).astype(np.int32)
        col=[blue,teal,gold][j]
        cv.polylines(im,[xy],False,tuple(int(c*.35) for c in col),1,cv.LINE_AA)
        cv.polylines(im,[xy[:i+1]],False,col,2,cv.LINE_AA)
        cv.circle(im,xy[i],4,col,-1)
    label(im,"0-60 deg",42,585,muted,.45);label(im,"0-50 N",1164,585,gold,.45)
    for k in range(0,16,3):label(im,f'{k} s',32+79*k,704,muted,.49)
    return im
if __name__=='__main__':
    with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','25','-i','-','-c:v','libx264','-threads','3','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'genesis-wall.mp4')],stdin=subprocess.PIPE) as enc:
        for i in range(0,len(frames),2):
            im=draw(i)
            if i==370:cv.imwrite(str(out/'genesis-wall.png'),im)
            enc.stdin.write(im.tobytes())
    assert enc.returncode==0
