"""Multi-mesh ray-cast camera with a fast path for the large static terrain mesh.

`MultiMeshRayCasterCamera` converts every target mesh through `trimesh.Trimesh` before uploading it
to Warp. For the training terrain (`/World/ground`, 180 tiles × 300×300 heightfield cells, tens of
millions of triangles) that Python/trimesh conversion takes many minutes and tens of GB of host
memory during `sim.reset()` — unusable for a training run. The single-mesh `RayCaster` reads the
same USD mesh directly from its points/face arrays in seconds.

This subclass pre-populates the shared Warp-mesh cache for static string targets using the static
`RayCaster` fast path; `MultiMeshRayCaster._initialize_warp_meshes` then finds the cached mesh and
still parses the small dynamic blocker cube through the normal (fast) MultiMesh path.
"""

from __future__ import annotations

import numpy as np

from isaaclab.sensors import MultiMeshRayCasterCamera, MultiMeshRayCasterCameraCfg
from isaaclab.utils import configclass


class FastGroundMultiMeshRayCasterCamera(MultiMeshRayCasterCamera):
    """`MultiMeshRayCasterCamera` with static string-target meshes loaded via the USD fast path."""

    def _initialize_warp_meshes(self):
        self._preload_static_target_meshes()
        super()._initialize_warp_meshes()

    def _preload_static_target_meshes(self) -> None:
        import omni
        import isaaclab.sim as sim_utils
        from isaaclab.terrains.trimesh.utils import make_plane
        from isaaclab.utils.warp import convert_to_warp_mesh
        from pxr import UsdGeom

        cache = self.meshes
        for entry in self.cfg.mesh_prim_paths:
            if not isinstance(entry, str):
                continue
            for target_prim in sim_utils.find_matching_prims(entry):
                target_path = str(target_prim.GetPath())
                if target_path in cache:
                    continue
                mesh_prim = sim_utils.get_first_matching_child_prim(
                    target_path, lambda prim: prim.GetTypeName() == "Plane"
                )
                if mesh_prim is None:
                    mesh_prim = sim_utils.get_first_matching_child_prim(
                        target_path, lambda prim: prim.GetTypeName() == "Mesh"
                    )
                    if mesh_prim is None or not mesh_prim.IsValid():
                        # Leave the error handling / message to the parent implementation.
                        continue
                    mesh = UsdGeom.Mesh(mesh_prim)
                    points = np.asarray(mesh.GetPointsAttr().Get())
                    transform_matrix = np.array(omni.usd.get_world_transform_matrix(mesh_prim)).T
                    points = np.matmul(points, transform_matrix[:3, :3].T)
                    points += transform_matrix[:3, 3]
                    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                    wp_mesh = convert_to_warp_mesh(points, indices, device=self.device)
                else:
                    mesh = make_plane(size=(2e6, 2e6), height=0.0, center_zero=True)
                    wp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=self.device)
                cache[target_path] = wp_mesh


@configclass
class BlockerAwareRayCasterCameraCfg(MultiMeshRayCasterCameraCfg):
    """Multi-mesh ray-cast camera config using the fast static-ground loader."""

    class_type: type = FastGroundMultiMeshRayCasterCamera
