import json
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.reconstruction.artifacts import export_result
from elesim_pilot.reconstruction.contracts import CompletedObject, Mesh, ObjectCloud, SceneObject, Task
from elesim_pilot.reconstruction.grasp_section import grasp_section_preview, select_grasp_sections


def box(*, open_face=False):
    center = np.array([.7, -.2, .4])
    signs = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                      [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    vertices = center + signs * [.03, .05, .09]
    faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    # Dense observed points sampled on the actual box faces.
    samples = []
    for face in faces:
        a,b,c = vertices[face]
        samples.extend(a+u*(b-a)+v*(c-a)
                       for u in np.linspace(0,1,21)
                       for v in np.linspace(0,1-u,21))
    if open_face:
        faces = faces[2:]
    return Mesh('target','world',vertices,faces),np.asarray(samples),center


def test_sections_pass_through_volume_center_and_choose_narrow_supported_jaws():
    mesh,measured,expected=box()
    sections=select_grasp_sections(mesh,measured)
    np.testing.assert_allclose(sections['center_world_m'],expected,atol=1e-12)
    assert sections['volume_m3']==pytest.approx(.06*.1*.18)
    assert set(sections['candidates'])=={'pinch','embrace'}
    pinch=sections['candidates']['pinch']
    assert pinch['jaw_span_m']==pytest.approx(.06)
    assert pinch['observed_contacts']==2
    preview = grasp_section_preview(sections)['candidates']
    assert set(preview) == {'pinch', 'embrace'}
    for mode, section in preview.items():
        assert 'contour_plane_m' not in section, mode
        contour=np.asarray(section['outline_world_m'])
        np.testing.assert_allclose((contour-expected)@section['normal_world'],0.,atol=1e-5)
        assert 3<=len(contour)<=48


def test_open_mesh_reports_section_unavailable():
    mesh,observed,_=box(open_face=True)
    sections=select_grasp_sections(mesh,observed)
    assert sections['candidates']=={}
    assert 'closed' in sections['reason']


def test_section_artifact_retains_exact_contour_and_is_bound_to_the_scene(tmp_path):
    mesh,observed,_=box()
    cloud=ObjectCloud('target','object','target','world',observed)
    result=SimpleNamespace(task=Task('section','target'), plan=None, provenance={},
                           objects=[SceneObject(CompletedObject(cloud,np.empty((0,3))),mesh)])
    sections=select_grasp_sections(mesh,observed)
    manifest=export_result(result,tmp_path/'scene',grasp_sections=sections)
    record=json.loads(manifest.read_text())['provenance']['grasp_sections']
    saved=(manifest.parent/record['file']).read_bytes()
    assert json.loads(saved)==sections
    assert hashlib.sha256(saved).hexdigest()==record['sha256']
