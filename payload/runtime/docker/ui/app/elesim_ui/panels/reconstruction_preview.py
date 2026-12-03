"""Render bounded scan geometry without loading scene files into the UI."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import imgui
import numpy as np

from elesim_ui.helpers import _color_u32, _draw_line, _draw_rect_filled, _draw_triangle_filled, scaled
from elesim_ui.panels.go2 import _draw_circle_filled


_COLORS = ((.20,.75,.96), (.95,.59,.27), (.42,.83,.52), (.79,.57,.96),
           (.94,.48,.65), (.31,.83,.77), (.92,.81,.35), (.56,.67,.97))


def preview_geometry(objects):
    """Accept at most one bounded point set or surface per instance."""
    if not isinstance(objects, list):
        return {}
    geometry = {}
    for instance in objects[:16]:
        if not isinstance(instance, dict):
            continue
        name = instance.get('id')
        if not isinstance(name, str) or not 1 <= len(name) <= 64:
            continue
        mesh = 'triangles' in instance
        raw = instance.get('vertices' if mesh else 'points')
        if not isinstance(raw, list) or not 1 <= len(raw) <= (384 if mesh else 192):
            continue
        try:
            points = np.asarray(raw, dtype=float)
            if points.shape != (len(raw),3) or not np.isfinite(points).all() or np.any(abs(points)>100):
                continue
            faces = None
            if mesh:
                raw_faces = instance['triangles']
                if not isinstance(raw_faces,list) or not 1 <= len(raw_faces) <= 384:
                    continue
                faces = np.asarray(raw_faces)
                if (faces.shape != (len(raw_faces),3) or faces.dtype.kind not in 'iu'
                        or faces.min()<0 or faces.max()>=len(points)):
                    continue
        except (ValueError, TypeError, OverflowError):
            continue
        geometry[name] = points, faces
    return geometry


def section_points(values, *, minimum=1, maximum=48):
    if not isinstance(values,list) or not minimum<=len(values)<=maximum:
        return None
    try:
        points=np.asarray(values,float)
    except (ValueError,TypeError,OverflowError):
        return None
    return points if (points.shape==(len(values),3) and np.isfinite(points).all()
                      and np.all(abs(points)<=100)) else None


@dataclass
class _PreviewCache:
    source: list
    geometry: dict
    view: tuple | None = None
    projection: tuple | None = None


def _project_geometry(geometry, yaw, pitch, x, y, width, height):
    cy,sy,cp,sp = np.cos(yaw),np.sin(yaw),np.cos(pitch),np.sin(pitch)
    camera = np.array([[cy,sy,0],[-sy*sp,cy*sp,cp],[sy*cp,-cy*cp,sp]])
    points = np.concatenate([points for points,_ in geometry.values()])
    low,high = points.min(axis=0),points.max(axis=0)
    center = (low+high)*.5
    size = max(float(np.linalg.norm(high-low)),.001)
    scale = .83*min(width,height)/size
    primitives = []
    labels = []
    for name,(vertices,triangles) in geometry.items():
        viewed = (vertices-center)@camera.T
        screen = viewed[:,:2]*[scale,-scale]+[x+width*.5,y+height*.5]
        color = _COLORS[hashlib.sha256(name.encode()).digest()[0]%len(_COLORS)]
        if triangles is None:
            rgba = _color_u32(*color,.55)
            primitives.extend((float(depth),False,tuple(point),rgba) for depth,point in zip(viewed[:,2],screen))
        else:
            faces = viewed[triangles]
            normals = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
            lengths = np.linalg.norm(normals,axis=1)
            for face,normal,length,depth in zip(triangles,normals,lengths,faces[:,:,2].mean(axis=1)):
                if length <= 1e-12:
                    continue
                light = .65+.35*abs(normal[2])/length
                rgba = _color_u32(*(c*light for c in color),.42)
                primitives.append((float(depth),True,tuple(map(tuple,screen[face])),rgba))
        labels.append((name,color))
    primitives.sort(key=lambda p:p[0])
    return camera, center, scale, labels, primitives


def draw_reconstruction_preview(controller, scan, *, section=None):
    raw = scan.get('geometry_preview')
    if not isinstance(raw, list) or not raw:
        controller._preview_cache = None
        return
    cache = getattr(controller, '_preview_cache', None)
    # Operator snapshots replace their decoded JSON. Remember the latest object
    # so an unchanged snapshot costs only an identity check on render frames.
    if cache is None or (cache.source is not raw and cache.source != raw):
        cache = controller._preview_cache = _PreviewCache(raw, preview_geometry(raw))
    else:
        cache.source = raw
    if not cache.geometry:
        return
    imgui.text('Reconstruction preview')
    width = max(1., imgui.get_content_region_available_width())
    height = scaled(controller.panel, 245)
    x,y = imgui.get_cursor_screen_pos()
    imgui.invisible_button('##scan-geometry-orbit',width,height)
    job = scan.get('job_id')
    if getattr(controller,'_preview_job',None)!=job or not hasattr(controller,'_preview_angles'):
        controller._preview_job = job
        controller._preview_angles = [-.65, .48]
    angles = controller._preview_angles
    if imgui.is_item_active() and imgui.is_mouse_dragging(0):
        dx,dy = imgui.get_io().mouse_delta
        angles[0] += dx*.012
        angles[1] = float(np.clip(angles[1]+dy*.012,-1.5,1.5))
    view = (*angles, x, y, width, height, imgui.get_style().alpha)
    if cache.view != view:
        cache.projection = _project_geometry(cache.geometry, *angles, x, y, width, height)
        cache.view = view
    camera, center, scale, labels, primitives = cache.projection
    draw = imgui.get_window_draw_list()
    _draw_rect_filled(draw,x,y,x+width,y+height,_color_u32(.07,.10,.15))
    for name,color in labels:
        imgui.text_colored(name,*color)
    point_radius = scaled(controller.panel, 2)
    for _,is_triangle,coords,rgba in primitives:
        if is_triangle:
            _draw_triangle_filled(draw,coords,rgba)
        else:
            _draw_circle_filled(draw,*coords,point_radius,rgba)
    if section:
        outline=section_points(section.get('outline_world_m'),minimum=3)
        if outline is not None:
            screen=((outline-center)@camera.T)[:,:2]*[scale,-scale]+[x+width*.5,y+height*.5]
            color=_color_u32(.98,.79,.23)
            for a,b in zip(screen,np.roll(screen,-1,axis=0)):
                _draw_line(draw,*a,*b,color,2.)
        contacts=section_points(section.get('contacts_world_m'),minimum=2,maximum=2)
        if contacts is not None:
            screen=((contacts-center)@camera.T)[:,:2]*[scale,-scale]+[x+width*.5,y+height*.5]
            color=_color_u32(1.,.43,.26)
            _draw_line(draw,*screen[0],*screen[1],color,1.)
            for u,v in screen:
                _draw_circle_filled(draw,float(u),float(v),scaled(controller.panel,4),color)
        origin=section_points([section.get('origin_world_m')],maximum=1)
        if origin is not None:
            u,v=((origin[0]-center)@camera.T)[:2]*[scale,-scale]+[x+width*.5,y+height*.5]
            _draw_circle_filled(draw,float(u),float(v),scaled(controller.panel,3),
                                _color_u32(.98,.79,.23))
