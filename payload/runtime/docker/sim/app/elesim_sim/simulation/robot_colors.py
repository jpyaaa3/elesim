"""Apply the Sim palette to visual meshes without changing the physical model."""

from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _part(mesh_path: str, link_name: str) -> str:
    # Camera replicas merge fixed joints. A single link can then contain
    # the calf and rubber foot, or node9, the camera and the gripper base.
    mesh = Path(mesh_path)
    if mesh.suffix == ".dae":
        return "go2_" + mesh.stem.removesuffix("_mirror")
    if mesh.stem in {"node_mesh", "node_end_mesh"}:
        return link_name
    return mesh.stem.removesuffix("_mesh") if mesh_path else link_name


def _lidar_vertices(mesh):
    # The Go2 shell and LiDAR share base.dae. Select complete components so
    # triangles on the curved face never interpolate between paint colours.
    vertices, indices = np.unique(mesh.vertices, axis=0, return_inverse=True)
    indices = indices.reshape(-1)
    faces = indices[mesh.faces]
    edges = coo_matrix(
        (np.ones(faces.size, dtype=bool), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
        shape=(len(vertices), len(vertices)),
    )
    count, components = connected_components(edges, directed=False)
    # Only the lower front assembly lies wholly in this box (base frame, m).
    x, _, z = vertices.T
    inside = np.ones(count, dtype=bool)
    np.logical_and.at(inside, components, (x > .215) & (z < -.020))
    return inside[components[indices]]


def apply_robot_colors(entity, colors):
    if not colors:
        return
    for link in entity.links:
        for visual in link.vgeoms:
            part = _part(visual.metadata.get("mesh_path", ""), link.name)
            color = colors.get(part)
            if color is None and part.startswith("node"):
                color = colors.get("node")
            if color is None and part.startswith("go2_"):
                color = colors.get("go2")
            if color is not None:
                visual.vmesh.set_color(tuple(color))
                if part == "go2_base" and "go2_lidar" in colors:
                    mesh = visual.vmesh.trimesh
                    rgba = np.where(_lidar_vertices(mesh)[:, None], colors["go2_lidar"], color)
                    mesh.visual.vertex_colors = np.rint(255 * np.clip(rgba, 0., 1.)).astype(np.uint8)
