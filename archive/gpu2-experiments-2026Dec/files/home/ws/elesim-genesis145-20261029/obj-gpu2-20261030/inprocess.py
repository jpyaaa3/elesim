"""Physical in-process InteractiveScene rebuild timing; no application motion after rebuild."""
import importlib.metadata as metadata
import json, time
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from unittest.mock import patch
import genesis as gs
import torch
from elesim_sim.runtime import AssetProcessor, GenesisApp, RuntimePrep, load_app_config
from elesim_protocol.scene_artifact import SceneArtifact
from genesis.engine.interactive_scene import InteractiveScene

ROOT=Path("/measure/obj-gpu2-20261030")
OUT=ROOT/"inprocess-result.json"
result={"complete":False,"scope":"in-process physical Scene reconstruction, fixed collision OBJ; original entity state restored by name; cameras and app controller rebinding excluded","versions":{name:metadata.version(name) for name in ("genesis-world","quadrants","torch")},"runs":[]}
def save():
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
def static_config(scene):
    solver=scene.sim.rigid_solver
    result={"n_entities":len(scene.entities),"n_links":int(solver.n_links),"n_geoms":int(solver.n_geoms)}
    for name,obj in (("rigid",solver.rigid_config),("collider",solver.collider.collider_config)):
        values={field.name:getattr(obj,field.name) for field in fields(obj)} if is_dataclass(obj) else vars(obj)
        result[name]={key:(value if type(value) in (bool,int,float,str) or value is None else str(value)[:120]) for key,value in values.items() if not key.startswith("_")}
    return result
bundle=load_app_config("/opt/elesim/config/app.installed.yaml",mode="remote")
assert not bundle.sim_config.use_hardware
cfg=replace(bundle.sim_config,build_dir="/opt/elesim/data/models/assemblies/zed-mini",enable_viewer=False,sim_camera_enable=False,sim_observer_camera_enable=False,scene_manifest="")
app=GenesisApp(params=bundle.sim_param,cfg=cfg,limit=bundle.joint_limit,model=replace(bundle.spawn_config,sim_target_enable=True),urdf_export_cfg=bundle.urdf_export_config,go2_locomotion_config=bundle.go2_locomotion_config,mapping_cfg=bundle.mapping_config)
try:
    urdf=AssetProcessor(app).prepare_assets()
    with patch("elesim_sim.vision.sim_camera.SimCameraPublisher",return_value=None):
        RuntimePrep(app).init_genesis(urdf,attach_scene_cameras=False)
    scene=app.sim_scene.scene
    assert gs.use_ndarray
    result["baseline_static_config"]=static_config(scene)
    original={}
    states={}
    for entity in scene.entities:
        desc=entity.desc
        original[entity.name]={"morph":desc.morphs[0] if len(desc.morphs)==1 else tuple(desc.morphs),"material":desc.material,"surface":desc.surface,"visualize_contact":desc.visualize_contact}
        states[entity.name]=(entity.get_qpos().clone(),entity.get_dofs_velocity().clone())
    result["original_entity_count"]=len(original)
    editor=InteractiveScene(scene)
    editor.pause()
    initial_scene_identity=id(scene)
    original_build=gs.Scene.build
    original_add=gs.Scene.add_entity
    for case in ("small-obj","medium-obj"):
        entity_kwargs=None
        for repeat in range(2):
            times={}
            def timed_build(self,*values,**options):
                began=time.perf_counter()
                try: return original_build(self,*values,**options)
                finally: times["scene_build_s"]=time.perf_counter()-began
            def timed_add(self,*values,**options):
                began=time.perf_counter()
                try: return original_add(self,*values,**options)
                finally:
                    if options.get("name")=="timing-object":
                        times["obj_add_s"]=time.perf_counter()-began
            started=time.perf_counter()
            artifact=SceneArtifact.load(ROOT/case/"scene.json")
            obj=artifact.objects[0]
            if entity_kwargs is None:
                entity_kwargs={**original,"timing-object":{"morph":gs.morphs.Mesh(file=str(obj.mesh_file),pos=(0.,0.,0.),scale=1.,fixed=True,collision=True,file_meshes_are_zup=True,align=False,decimate=False,convexify=False,watertighten=None)}}
            with patch.object(gs.Scene,"build",timed_build),patch.object(gs.Scene,"add_entity",timed_add):
                editor.rebuild(entities_kwargs=entity_kwargs)
                scene.step()
                torch.cuda.synchronize()
            rebuilt=time.perf_counter()
            assert id(scene)==initial_scene_identity
            assert len(scene.entities)==len(original)+1
            for name,(qpos,velocity) in states.items():
                entity=scene.get_entity(name)
                if qpos.numel(): entity.set_qpos(qpos)
                if velocity.numel(): entity.set_dofs_velocity(velocity)
            torch.cuda.synchronize()
            restored=time.perf_counter()
            for name,(qpos,velocity) in states.items():
                entity=scene.get_entity(name)
                assert torch.allclose(entity.get_qpos(),qpos,atol=1e-6,rtol=1e-6),name+" qpos"
                assert torch.allclose(entity.get_dofs_velocity(),velocity,atol=1e-6,rtol=1e-6),name+" velocity"
            row={"mesh_case":case,"repeat":repeat,"first_import_of_this_mesh":repeat==0,"manifest_validation_and_rebuild_s":rebuilt-started,"state_restore_s":restored-rebuilt,"total_through_state_restore_s":restored-started,"state_verified":True,"scene_identity_preserved":True,"entity_count":len(scene.entities),"scene_revision":artifact.revision,**times}
            row["static_config"]=static_config(scene)
            result["runs"].append(row)
            save()
            print("INPROCESS",json.dumps(row),flush=True)
    result["complete"]=True
finally:
    save()
    app.sim_scene.close_frame_dispatchers()
    app.sim_scene.close_camera_publishers()
    gs.destroy()
