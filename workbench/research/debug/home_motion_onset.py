"""Compare stationary and prescribed-arm solver paths at a recorded capture pose."""
import argparse
from dataclasses import replace
import json

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_protocol import SimQ
from elesim_sim.config import load_app_config
from elesim_sim.control_state import SimulationStateSource
from elesim_sim.runtime import AssetProcessor, GenesisApp, RuntimePrep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=float, nargs=4, required=True)
    args = parser.parse_args()
    capture = np.asarray(args.capture)
    bundle = load_app_config('/opt/elesim/config/app.installed.yaml')
    cfg = replace(bundle.sim_config, enable_viewer=False, sim_camera_enable=False,
                  sim_observer_camera_enable=False, build_dir='/opt/elesim/data/models/assemblies/zed-mini')
    app = GenesisApp(params=replace(bundle.sim_param, realtime=False), cfg=cfg, limit=bundle.joint_limit,
                     model=bundle.spawn_config, urdf_export_cfg=bundle.urdf_export_config,
                     go2_locomotion_config=bundle.go2_locomotion_config, mapping_cfg=bundle.mapping_config,
                     state_source=SimulationStateSource(bundle.mapping_config))
    urdf = AssetProcessor(app).prepare_assets()
    RuntimePrep(app).init_genesis(urdf, attach_scene_cameras=False)
    scene = app.sim_scene
    scene.mover.set_4dof_instant(*capture)
    for mode in ('stationary', 'zero_sweep', 'slide', 'stationary'):
        for _ in range(180):
            scene.apply_sim_q(SimQ(*capture))
            scene.step()
        def frame():
            wxyz = scene.go2_entity.get_quat().detach().cpu().numpy().reshape(4)
            return Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
        reference = frame()
        drift = []
        for i in range(30):
            q = capture.copy()
            if mode == 'slide':
                q[0] -= .00001 * (i+1)
            scene.apply_sim_q(SimQ(*q), timed_velocity=(0.,)*4)
            if mode == 'zero_sweep':
                scene.mover._ideal_step_start = scene.mover._q_cmd.copy()
            scene.step()
            drift.append(float(np.linalg.norm(frame()-reference)))
        print('HOME_ONSET', json.dumps(dict(mode=mode, drift=drift)), flush=True)


if __name__ == '__main__':
    main()
