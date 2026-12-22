"""Aligned overhead RGB, depth and instance rendering for each simulation world."""
import mujoco
import numpy as np
import torch

import api
from . import scene


class Camera:
    """Render aligned RGB, depth and private entity images for all worlds."""

    def __init__(self, simulation):
        self.sim = simulation
        self.height, self.width = scene.CAMERA_SIZE
        self.focal = float(api.CAMERA_K[0, 0])
        self.renderer = mujoco.Renderer(simulation.model, height=self.height, width=self.width)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = (1, 0, 1, 0, 0, 0)
        self.option.sitegroup[:] = 0

    def entity_image(self, world):
        """Select a world's overhead view and render its private cube IDs."""
        renderer = self.renderer
        renderer.update_scene(self.sim.world_data[world], camera="overhead", scene_option=self.option)
        renderer.enable_segmentation_rendering()
        ids = renderer.render()
        renderer.disable_segmentation_rendering()
        cube = np.full(ids.shape[:2], -1, dtype=np.int64)
        is_geom = ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
        cube[is_geom] = self.sim.geom_cube.numpy()[ids[..., 0][is_geom]]
        return cube

    def render(self):
        """Render three aligned passes at the same pose; only RGB and metric depth enter vision."""
        sim, renderer = self.sim, self.renderer
        colours, depths, entities = [], [], []
        cube_for_geom = sim.geom_cube.numpy()
        for world in range(sim.num_envs):
            entities.append(self.entity_image(world))
            view = renderer.scene
            view.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            for geom in view.geoms[:view.ngeom]:
                if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and cube_for_geom[geom.objid] >= 0:
                    geom.rgba[:] = sim.geom_rgba[world, geom.objid].numpy()

            colours.append(renderer.render())
            renderer.enable_depth_rendering()
            depths.append(renderer.render().clip(max=api.DEPTH_LIMIT))
        return (torch.from_numpy(np.stack(colours)).float().div_(255),
                torch.from_numpy(np.stack(depths)), torch.from_numpy(np.stack(entities)))

    def close(self):
        self.renderer.close()
