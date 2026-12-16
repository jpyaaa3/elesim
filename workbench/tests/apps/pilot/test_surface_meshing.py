import importlib.util
from functools import partial
import multiprocessing
import os
import time

import numpy as np
import pytest

from elesim_pilot.reconstruction import meshing
from elesim_pilot.reconstruction.artifacts import export_result
from elesim_pilot.reconstruction.contracts import CompletedObject, ObjectCloud, SceneObject, Task
from elesim_pilot.reconstruction.meshing import PoissonSurface, supported_points, topology
from elesim_pilot.reconstruction.isosurface import marching_tetrahedra
from elesim_pilot.reconstruction.models import load_model
from elesim_pilot.reconstruction.pipeline import PipelineCancelled, Result, call_model
from elesim_pilot.reconstruction.providers import VoxelSurface
from elesim_protocol.scene_artifact import SceneArtifact


def shape(observed, predicted=()):
    return CompletedObject(ObjectCloud('target', 'fixture', 'target', 'world', observed),
                           np.asarray(predicted, dtype=float).reshape(-1, 3))


def spatial_cloud():
    return shape([[x*.01, y*.01, z*.01] for x in (0, 1) for y in (0, 1) for z in (0, 1)])


def test_generated_support_does_not_drop_observations_or_mutate_original_completion():
    observed = np.array([[0., 0., 0.], [.1, 0., 0.]])
    dense = np.array([[.05+x*.001, y*.001, .002] for x in range(3) for y in range(3)])
    generated = np.vstack((dense, [4., 4., 4.]))
    cloud = shape(observed, generated)
    points, diagnostics = supported_points(cloud, 8, .01)
    np.testing.assert_array_equal(points[:2], observed)
    np.testing.assert_array_equal(points[2:], dense)
    np.testing.assert_array_equal(cloud.predicted, generated)
    assert diagnostics['meshed_generated_points'] == 9
    assert diagnostics['rejected_generated_points'] == 1


@pytest.mark.parametrize('options', [
    {'depth': 10}, {'depth': True}, {'normal_radius_m': float('nan')},
    {'normal_neighbors': 3}, {'threads': 9}, {'timeout_s': 0.},
    {'density_trim_quantile': .5}, {'min_generated_neighbors': -1},
    {'generated_neighbor_radius_m': 0.}, {'unknown': 1},
    {'remesh_resolution_m': .0001}, {'max_grid_points': 4_000_001},
    {'density_trim_quantile': .01}, {'linear_fit': 1},
    {'remesh_max_resolution_m':.003}, {'remesh_max_resolution_m':.021},
    {'remesh_max_resolution_m':float('nan')},
    {'remesh_resolution_m':0.,'remesh_max_resolution_m':.008},
])
def test_invalid_surface_parameters_fail_before_native_import(options):
    reason = next(iter(options))
    if "unknown" in options:
        reason = "invalid Poisson surface options"
    elif options.get("density_trim_quantile") == .01:
        reason = "density trimming must be disabled"
    elif "remesh_max_resolution_m" in options:
        reason = "remesh_max_resolution_m"
    with pytest.raises(ValueError, match=reason):
        PoissonSurface(options=options, assets={})


def test_missing_library_is_reported_before_scan_motion(monkeypatch):
    monkeypatch.setattr(meshing.importlib.util, 'find_spec', lambda _: None)
    with pytest.raises(RuntimeError, match='Pilot meshing extra'):
        PoissonSurface(options={}, assets={}).prepare()


def test_planar_input_requires_more_views_instead_of_inventing_a_solid(monkeypatch):
    model = PoissonSurface(options={}, assets={})
    monkeypatch.setattr(model, 'prepare', lambda: None)
    with pytest.raises(ValueError, match='more distinct views'):
        model.mesh(shape([[x, y, 0.] for x in range(3) for y in range(3)]), Task('plane', 'target'))


def test_cancellation_before_native_import():
    with pytest.raises(PipelineCancelled):
        PoissonSurface(options={}, assets={}).mesh(spatial_cloud(), Task('cancelled', 'target'),
                                                  cancelled=lambda: True)


def exit_139(*args):
    os._exit(139)


def hang(*args, started=None):
    if started is not None:
        started.set()
    time.sleep(20)


def worker_context(monkeypatch, target):
    real = multiprocessing.get_context('spawn')
    class Context:
        Pipe = staticmethod(real.Pipe)
        @staticmethod
        def Process(**kwargs):
            return real.Process(target=target, args=kwargs['args'], daemon=True)
    monkeypatch.setattr(meshing.multiprocessing, 'get_context', lambda _: Context())
    return {process.pid for process in multiprocessing.active_children()}


def test_native_exit_139_does_not_kill_pilot_or_leave_a_child(monkeypatch):
    before = worker_context(monkeypatch, exit_139)
    model = PoissonSurface(options={}, assets={})
    monkeypatch.setattr(model, 'prepare', lambda: None)
    with pytest.raises(RuntimeError, match=r'without a result \(exit 139\)'):
        model.mesh(spatial_cloud(), Task('failure', 'target'))
    assert {process.pid for process in multiprocessing.active_children()} == before


def test_deadline_terminates_only_the_owned_worker(monkeypatch):
    before = worker_context(monkeypatch, hang)
    model = PoissonSurface(options={'timeout_s': 1.}, assets={})
    monkeypatch.setattr(model, 'prepare', lambda: None)
    with pytest.raises(TimeoutError, match='deadline'):
        model.mesh(spatial_cloud(), Task('timeout', 'target'))
    assert {process.pid for process in multiprocessing.active_children()} == before


def test_cancellation_during_native_work_terminates_the_child(monkeypatch):
    started = multiprocessing.get_context('spawn').Event()
    before = worker_context(monkeypatch, partial(hang, started=started))
    model = PoissonSurface(options={'timeout_s': 10.}, assets={})
    monkeypatch.setattr(model, 'prepare', lambda: None)
    with pytest.raises(PipelineCancelled, match="surface reconstruction cancelled"):
        model.mesh(spatial_cloud(), Task('cancelled', 'target'), cancelled=started.is_set)
    assert started.is_set()
    assert {process.pid for process in multiprocessing.active_children()} == before


def test_same_factory_contract_loads_surface_mesher_without_native_import(tmp_path):
    model = load_model('mesher', {'factory': 'elesim_pilot.reconstruction.meshing:PoissonSurface'}, tmp_path)
    assert model.implementation.version == 'screened-poisson-surface-v2'


def test_pipeline_prepare_uses_the_same_cooperative_cancellation_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(meshing.importlib.util, 'find_spec', lambda _: object())
    model = load_model('mesher', {'factory': 'elesim_pilot.reconstruction.meshing:PoissonSurface'}, tmp_path)
    call_model(model, 'prepare')
    # Request cancellation after pipeline entry, before the adapter probes Open3D.
    checks = iter([False, True])
    monkeypatch.setattr(meshing.importlib.util, 'find_spec', lambda _: pytest.fail("probe after cancellation"))
    with pytest.raises(PipelineCancelled, match="surface reconstruction cancelled"):
        call_model(model, 'prepare', cancelled=lambda: next(checks))


def test_topology_distinguishes_vertex_contact_from_shared_triangle_edges():
    cloud = shape([[0., 0., 0.], [.01, .01, .01]])
    mesh = VoxelSurface(options={'voxel_m': .01}, assets={}).mesh(cloud, Task('contact', 'target'))
    metrics = topology(mesh.vertices, mesh.triangles)
    assert metrics['mesh_vertex_components'] == 1
    assert metrics['mesh_edge_components'] == 2
    assert metrics['nonmanifold_edges'] == 0


def test_zero_surface_interpolates_a_plane_and_shares_edges_across_cells():
    grid = np.indices((3,3,3)).transpose(1,2,3,0)*.005
    origin = np.array([.03, -.02, .6])
    vertices, faces = marching_tetrahedra(grid[:,:,:,2]-.0041, origin, .005)
    np.testing.assert_allclose(vertices[:,2], .6041)
    normals = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],
                       vertices[faces[:,2]]-vertices[faces[:,0]])
    assert np.all(normals[:,2] > 0)
    metrics = topology(vertices, faces)
    assert metrics['mesh_edge_components'] == metrics['mesh_vertex_components'] == 1
    assert metrics['nonmanifold_edges'] == metrics['inconsistent_winding_edges'] == 0
    with pytest.raises(ValueError, match='triangle budget'):
        marching_tetrahedra(grid[:,:,:,2]-.0041, origin, .005, max_triangles=1)


def test_triangle_budget_matches_emitted_faces_for_all_cube_sign_patterns():
    from elesim_pilot.reconstruction.isosurface import triangle_count
    bits = np.arange(8).reshape(2, 2, 2).T
    for mask in range(256):
        negative = (mask >> bits) & 1
        count = triangle_count(negative)
        if mask in (0,255):
            assert count == 0
            continue
        _, faces = marching_tetrahedra(.5-negative,np.zeros(3),.005,max_triangles=count)
        assert len(faces) == count, f"cube sign mask {mask:08b}"


def test_budget_retry_stays_inside_declared_resolution_and_records_the_effective_step(monkeypatch):
    from elesim_pilot.reconstruction.isosurface import SurfaceBudgetExceeded
    steps=[]
    def fit(surface,options,ray_scene):
        steps.append(options['remesh_resolution_m'])
        if steps[-1]<.006:raise SurfaceBudgetExceeded('triangle budget')
        return surface,dict(grid_bound_unchanged=True)
    monkeypatch.setattr(meshing,'_regularize_at_resolution',fit)
    result,diagnostics=meshing._regularize_surface('surface',dict(remesh_resolution_m=.004,remesh_max_resolution_m=.006))
    assert steps==[.004,.005,.006] and result=='surface'
    assert diagnostics['remesh_resolution_m']==.006
    assert diagnostics['remesh_requested_resolution_m']==.004
    assert diagnostics['remesh_attempts_m']==steps


@pytest.mark.skipif(importlib.util.find_spec('open3d') is None, reason='Open3D meshing extra unavailable')
def test_remesh_retries_share_one_native_scene(monkeypatch):
    import open3d as o3d
    from elesim_pilot.reconstruction.isosurface import SurfaceBudgetExceeded
    surface = o3d.geometry.TriangleMesh.create_sphere(radius=.05)
    scenes = []
    def fit(surface, options, ray_scene):
        scenes.append(ray_scene())
        if len(scenes) < 3:
            raise SurfaceBudgetExceeded('triangle budget')
        return surface, {}
    monkeypatch.setattr(meshing,'_regularize_at_resolution',fit)
    meshing._regularize_surface(surface, dict(remesh_resolution_m=.004,remesh_max_resolution_m=.008,threads=1))
    assert len(scenes) == 3 and all(item is scenes[0] for item in scenes)


def test_geometry_errors_are_never_hidden_by_budget_coarsening(monkeypatch):
    steps=[]
    def failed(surface,options,ray_scene):
        steps.append(options['remesh_resolution_m']);raise ValueError('invalid surface')
    monkeypatch.setattr(meshing,'_regularize_at_resolution',failed)
    with pytest.raises(ValueError,match='invalid surface'):
        meshing._regularize_surface(None,dict(remesh_resolution_m=.004,remesh_max_resolution_m=.008))
    assert steps==[.004]


@pytest.mark.parametrize('maximum,expected',[(None,[.004]),(.005,[.004,.005])])
def test_budget_retry_stops_at_the_limit_and_requires_an_explicit_opt_in(monkeypatch,maximum,expected):
    from elesim_pilot.reconstruction.isosurface import SurfaceBudgetExceeded
    steps=[]
    def failed(surface,options,ray_scene):
        steps.append(options['remesh_resolution_m']);raise SurfaceBudgetExceeded('triangle budget')
    monkeypatch.setattr(meshing,'_regularize_at_resolution',failed)
    with pytest.raises(SurfaceBudgetExceeded):
        meshing._regularize_surface(None,dict(remesh_resolution_m=.004,remesh_max_resolution_m=maximum))
    assert steps==expected


@pytest.mark.parametrize('scale,offset', [(.001,0.), (1.,0.), (1000.,0.), (.001,100.)])
def test_separating_axes_keep_true_crossings_and_filter_disjoint_near_coplanar_faces(scale,offset):
    a = np.array([[0.,0.,0.], [.003,0.,0.], [0.,.003,0.]])
    crossing = np.array([[.001,.001,-.001], [.001,.001,.001], [.002,.001,0.]])
    coplanar_gap = np.array([[.0031,0.,0.], [0.,.0031,0.], [.0031,.0031,0.]])
    touching = np.array([[.003,0.,0.], [.004,0.,0.], [.003,.001,0.]])
    # Real sphere regression: triangles touch the same grid-face plane at two
    # different points, so their AABBs touch but the triangles are disjoint.
    near_a = np.array([[.27597241123319227,-.01202693470600509,.7999725504264594],
        [.275971413413424,-.012027932525773374,.8], [.2759367542637866,-.011999485132464585,.8]])
    near_b = np.array([[.27594191615380625,-.011999485132464585,.7999420553470734],
        [.27377103186200036,-.010228314077197043,.8], [.2738569160475809,-.01014242989161647,.797857055240848]])
    left = np.stack((a,a,a,near_a))*scale+offset
    right = np.stack((crossing,coplanar_gap,touching,near_b))*scale+offset
    np.testing.assert_array_equal(meshing._separated_triangles(left,right), [False,True,False,True])


@pytest.mark.skipif(importlib.util.find_spec('open3d') is None, reason='Open3D meshing extra unavailable')
def test_native_cleanup_cancels_reverse_duplicates_and_bounds_rounding_displacement():
    import open3d as o3d
    vertices = np.array([[0.,0.,0.], [.01,0.,0.], [0.,.01,0.], [0.,0.,.01],
                         [.005,-.002,0.], [.01,0.,.00000005]])
    faces = np.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3],
                      [0,1,4], [0,4,5]])
    surface = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                      o3d.utility.Vector3iVector(faces))
    diagnostics = meshing._clean_surface(surface, .000001)
    assert diagnostics['cancelled_opposite_triangles'] == 2
    assert diagnostics['weld_max_displacement_m'] <= .000001
    assert len(surface.triangles) == 4 and len(surface.vertices) == 4
    metrics = topology(np.asarray(surface.vertices), np.asarray(surface.triangles))
    assert metrics['boundary_edges'] == metrics['nonmanifold_edges'] == 0


@pytest.mark.skipif(importlib.util.find_spec('open3d') is None, reason='Open3D meshing extra unavailable')
def test_component_filter_uses_metric_area_and_preserves_multiple_substantial_parts():
    import open3d as o3d
    def tetra(size, offset):
        item = o3d.geometry.TriangleMesh.create_tetrahedron(radius=size)
        return item.translate(offset)
    surface = tetra(.01, [0.,0.,0.])+tetra(.01, [.05,0.,0.])+tetra(.0001, [.1,0.,0.])
    diagnostics = meshing._clean_surface(surface, .000001, .000025)
    assert diagnostics['removed_small_components'] == 1
    assert 0 < diagnostics['removed_component_area_m2'] < .000025
    assert topology(np.asarray(surface.vertices), np.asarray(surface.triangles))['mesh_edge_components'] == 2


@pytest.mark.skipif(importlib.util.find_spec('open3d') is None, reason='Open3D meshing extra unavailable')
def test_distance_field_budget_fails_before_allocating_the_grid():
    import open3d as o3d
    surface = o3d.geometry.TriangleMesh.create_sphere(radius=.05)
    options = PoissonSurface(options={'max_grid_points':10}, assets={}).options
    with pytest.raises(ValueError, match='grid budget'):
        meshing._regularize_surface(surface, options)


@pytest.mark.skipif(importlib.util.find_spec('open3d') is None, reason='Open3D meshing extra unavailable')
@pytest.mark.parametrize('geometry', ['sphere', 'torus'])
def test_native_poisson_fits_points_preserves_a_real_opening_and_exports(geometry, tmp_path):
    if geometry == 'sphere':
        z = np.linspace(-.999, .999, 1000)
        angle = np.arange(1000)*np.pi*(3-np.sqrt(5))
        observed = .04*np.column_stack((np.sqrt(1-z*z)*np.cos(angle),
                                       np.sqrt(1-z*z)*np.sin(angle), z))
    else:
        u, v = np.meshgrid(np.linspace(0, 2*np.pi, 60, endpoint=False),
                           np.linspace(0, 2*np.pi, 20, endpoint=False))
        observed = np.column_stack(((.03+.01*np.cos(v.ravel()))*np.cos(u.ravel()),
                                    (.03+.01*np.cos(v.ravel()))*np.sin(u.ravel()), .01*np.sin(v.ravel())))
    center = np.array([.3, .02, .8])
    cloud = shape(observed+center)
    model = PoissonSurface(options={'depth': 7, 'density_trim_quantile': 0.}, assets={})
    task = Task(geometry, 'target')
    mesh = model.mesh(cloud, task)
    diagnostics = model.diagnostics()
    assert diagnostics['nonmanifold_edges'] == diagnostics['inconsistent_winding_edges'] == 0
    assert diagnostics['boundary_edges'] == 0
    assert diagnostics['mesh_edge_components'] == 1
    if geometry == 'sphere':
        assert np.quantile(np.abs(np.linalg.norm(mesh.vertices-center, axis=1)-.04), .95) < .003
    else:
        assert np.min(np.linalg.norm((mesh.vertices-center)[:, :2], axis=1)) > .017
        assert len(mesh.vertices)-len(mesh.triangles)//2 == 0  # torus Euler characteristic
    manifest = export_result(Result(task, (SceneObject(cloud, mesh),), None, diagnostics), tmp_path/'scene')
    assert SceneArtifact.load(manifest).objects[0].object_id == 'target'
    with np.load(manifest.parent/'target.npz', allow_pickle=False) as packet:
        np.testing.assert_array_equal(packet['observed'], cloud.cloud.observed)
        np.testing.assert_array_equal(packet['predicted'], cloud.predicted)
