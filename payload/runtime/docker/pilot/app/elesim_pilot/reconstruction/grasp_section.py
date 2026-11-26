"""Geometric grasp section proposals from a reconstructed metric mesh."""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree


_SUPPORT_M = .012


def _solid(vertices, faces):
    used, indices = np.unique(faces, return_inverse=True)
    vertices, faces = vertices[used], indices.reshape(-1, 3)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    balance = np.bincount(ids, weights=np.where(edges[:, 0]<edges[:, 1], 1, -1))
    if np.any(counts!=2) or np.any(balance):
        raise ValueError('mesh must have closed, consistently oriented shells')
    graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(vertices), len(vertices)))
    components, labels = connected_components(graph, directed=False)
    face_labels = labels[faces[:, 0]]
    order = np.argsort(face_labels, kind='stable')
    shells = np.split(faces[order], np.cumsum(np.bincount(face_labels,minlength=components))[:-1])
    volumes, centers = [], []
    for shell in shells:
        anchor = vertices[np.unique(shell)].mean(axis=0)
        triangles = vertices[shell]-anchor
        signed = np.einsum('ij,ij->i', triangles[:,0],
                           np.cross(triangles[:,1], triangles[:,2]))/6
        volume = signed.sum()
        if abs(volume)<1e-12:
            raise ValueError('mesh shell has negligible enclosed volume')
        volumes.append(abs(volume))
        centers.append(anchor+np.average(triangles.sum(axis=1)/4, axis=0, weights=signed))
    dominant = int(np.argmax(volumes))
    if volumes[dominant] < .95*sum(volumes):
        raise ValueError('mesh has multiple substantial shells')
    return shells[dominant], centers[dominant], volumes[dominant]


def _normals(vertices):
    _, axes = np.linalg.eigh(np.cov(vertices.T))
    unique = []
    for basis in (np.eye(3), axes):
        for xyz in product((0., 1., -1.), repeat=3):
            vector = np.asarray(xyz)
            nonzero = vector[vector!=0]
            if not len(nonzero) or nonzero[0]<0:
                continue
            normal = basis@vector/np.linalg.norm(vector)
            if not any(abs(normal@known)>.999 for known in unique):
                unique.append(normal)
    return unique


def _cross(a, b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _ring(vertices, faces, center, normal):
    seed = np.eye(3)[np.argmin(abs(normal))]
    u = np.cross(normal,seed)
    u /= np.linalg.norm(u)
    basis = np.array([u, np.cross(normal,u)])
    relative = vertices-center
    heights = relative@normal
    heights[abs(heights)<1e-9] = 0.
    face_heights = heights[faces]
    cuts = faces[(face_heights.min(axis=1)<=0)&(face_heights.max(axis=1)>=0)]
    neighbors = {}
    coordinates = {}
    for face in cuts:
        values=heights[face]
        if not np.any(values):
            return None
        crossings = [relative[i] for i in face[values==0]]
        for a,b in zip(face,np.roll(face,-1)):
            ha,hb=heights[a],heights[b]
            if ha*hb<0:
                crossings.append(relative[a]+(relative[b]-relative[a])*(ha/(ha-hb)))
        if len(crossings)!=2:
            continue
        nodes=[]
        for point in crossings:
            xy=basis@point
            key=tuple(np.rint(xy/1e-8).astype(np.int64))
            coordinates.setdefault(key,xy)
            nodes.append(key)
        a,b=nodes
        if a!=b:
            neighbors.setdefault(a,set()).add(b)
            neighbors.setdefault(b,set()).add(a)
    if len(neighbors)<3 or any(len(adjacent)!=2 for adjacent in neighbors.values()):
        return None
    start=min(neighbors)
    path=[start]
    previous,current=start,min(neighbors[start])
    while current!=start and len(path)<len(neighbors):
        path.append(current)
        next_point,=neighbors[current]-{previous}
        previous,current=current,next_point
    if current!=start or len(path)!=len(neighbors):
        return None
    ring = np.asarray([coordinates[key] for key in path])
    area = _cross(ring,np.roll(ring,-1,axis=0)).sum()/2
    if abs(area)<1e-8:
        return None
    return (ring if area>0 else ring[::-1]),basis,abs(area)


def _ray_contacts(ring, direction):
    following = np.roll(ring,-1,axis=0)
    across = _cross(direction,ring)
    end = np.roll(across,-1)
    # Half-open crossings count a shared vertex once.
    hit = np.flatnonzero((across>0)!=(end>0))
    if len(hit)!=2:
        return None
    edges = following[hit]-ring[hit]
    contacts = ring[hit]+edges*(-across[hit]/(end[hit]-across[hit]))[:,None]
    order = np.argsort(contacts@direction)
    contacts,edges=contacts[order],edges[order]
    if not contacts[0]@direction<0<contacts[1]@direction:
        return None
    return contacts,edges


def _contains_center(ring):
    following=np.roll(ring,-1,axis=0)
    crossing=(ring[:,1]>0)!=(following[:,1]>0)
    start,end=ring[crossing],following[crossing]
    x=start[:,0]-start[:,1]*(end[:,0]-start[:,0])/(end[:,1]-start[:,1])
    return np.count_nonzero(x>0)%2==1 and not np.any(abs(x)<1e-9)


def _sample_loop(outline, count):
    closed = np.vstack((outline,outline[0]))
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(closed,axis=0),axis=1))]
    samples = np.linspace(0,distance[-1],count,endpoint=False)
    return np.column_stack([np.interp(samples,distance,column) for column in closed.T])


def _pinch(ring, hull, basis, center, observed):
    # Include normals to real hull edges as well as uniform trial directions.
    edges=np.diff(np.vstack((hull,hull[0])),axis=0)
    angles=np.linspace(0,np.pi,24,endpoint=False)
    if len(edges)>48:
        edges=edges[np.linspace(0,len(edges)-1,48,dtype=int)]
    angles=np.unique(np.r_[angles,np.mod(np.arctan2(edges[:,1],edges[:,0])+np.pi/2,np.pi)])
    best=None
    for angle in angles:
        direction=np.array([np.cos(angle),np.sin(angle)])
        pair=_ray_contacts(ring,direction)
        if pair is None:
            continue
        contacts,tangents=pair
        alignment=float(np.min(abs(_cross(direction,tangents))/np.linalg.norm(tangents,axis=1)))
        if alignment<np.cos(np.deg2rad(30)):
            continue
        low,high=np.min(hull@direction),np.max(hull@direction)
        chord=contacts@direction
        if max(chord[0]-low,high-chord[1])>max(.001,.02*(high-low)):
            continue
        world=contacts@basis+center
        support=int(np.count_nonzero(observed.query(world)[0]<=_SUPPORT_M))
        key=(support,-(high-low),alignment,-abs(chord.sum()))
        if best is None or key>best[0]:
            best=(key,dict(jaw_span_m=float(high-low),normal_alignment=alignment,
                          observed_contacts=support,contacts_world_m=world.tolist(),
                          closing_axis_world=(direction@basis).tolist()))
    return best


def select_grasp_sections(mesh, measured, *, cancelled=lambda:False):
    """Return review-only pinch and embrace sections through a volume centroid."""
    output=dict(schema_version=1, target_id=mesh.object_id, frame_id=mesh.frame_id,
                center_method='reconstructed_uniform_volume', observed_support_radius_m=_SUPPORT_M,
                candidates={})
    vertices=mesh.vertices
    try:
        faces,center,volume=_solid(vertices,mesh.triangles)
    except ValueError as error:
        return {**output,'reason':str(error)}
    measured=np.asarray(measured,float)
    if not len(measured):
        return {**output,'reason':'no measured surface for section support'}
    observed=cKDTree(measured)
    output.update(center_world_m=center.tolist(),volume_m3=float(volume))
    best={}
    for normal in _normals(vertices[np.unique(faces)]):
        if cancelled():
            raise InterruptedError('grasp section selection cancelled')
        cut=_ring(vertices,faces,center,normal)
        if cut is None:
            continue
        ring,basis,area=cut
        if not _contains_center(ring):
            continue
        try:
            hull=ConvexHull(ring)
        except QhullError:
            continue
        outline=ring@basis+center
        support=float(np.mean(observed.query(_sample_loop(outline,96))[0]<=_SUPPORT_M))
        perimeter=float(np.linalg.norm(ring-np.roll(ring,-1,axis=0),axis=1).sum())
        data=dict(origin_world_m=center.tolist(),normal_world=normal.tolist(),basis_world=basis.tolist(),
                  contour_plane_m=ring.tolist(),area_m2=float(area),perimeter_m=perimeter,
                  equivalent_diameter_m=float(2*np.sqrt(area/np.pi)),observed_support=support)
        embrace=(support,float(area/hull.volume),4*np.pi*area/perimeter**2,-perimeter)
        if 'embrace' not in best or embrace>best['embrace'][0]:
            best['embrace']=(embrace,data)
        pinch=_pinch(ring,ring[hull.vertices],basis,center,observed)
        if pinch is not None:
            key,contacts=pinch
            key=(*key[:2],support,*key[2:])
            if 'pinch' not in best or key>best['pinch'][0]:
                best['pinch']=(key,{**data,**contacts})
    output['candidates']={mode:payload for mode,(_,payload) in best.items()}
    if not best:
        output['reason']='no single closed section supported at the estimated center'
    return output


def grasp_section_preview(result):
    preview={**result,'candidates':{}}
    for mode,candidate in result['candidates'].items():
        outline=np.asarray(candidate['contour_plane_m'])@candidate['basis_world']+candidate['origin_world_m']
        if len(outline)>48:
            outline=_sample_loop(outline,48)
        preview['candidates'][mode]={
            key:value for key,value in candidate.items() if key!='contour_plane_m'}
        preview['candidates'][mode]['outline_world_m']=np.round(outline,5).tolist()
    return preview
