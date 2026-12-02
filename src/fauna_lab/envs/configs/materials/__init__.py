# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Custom floor materials for simulation environments."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable

import numpy as np
from isaaclab.sim.spawners.materials.visual_materials_cfg import VisualMaterialCfg  # type: ignore  # type: ignore
from isaaclab.utils import configclass  # type: ignore  # type: ignore

from . import textures


def _ensure_texture_png(generator: Callable[..., np.ndarray], name: str, **kwargs: object) -> str:
    """Generate a texture PNG and return its path.

    Always regenerates to pick up any parameter changes.
    """
    path = os.path.join(tempfile.gettempdir(), f"fauna_floor_{name}.png")
    from PIL import Image  # type: ignore

    img_array = generator(**kwargs)
    Image.fromarray(img_array).save(path)
    return path


def _spawn_textured_omnipbr(prim_path: str, cfg: TexturedFloorCfg):  # type: ignore  # noqa: ANN001
    """Spawn an OmniPBR material with a procedurally-generated diffuse texture."""
    import omni.kit.commands  # type: ignore
    from isaaclab.sim.utils.stage import get_current_stage  # type: ignore
    from pxr import Sdf, Usd  # type: ignore

    # Lab v3's SimulationContext attaches the in-memory stage to the USD context before scene
    # setup runs, so the stage is already the one the Kit commands below act on.
    stage: Usd.Stage = get_current_stage()

    if stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")

    texture_path = _ensure_texture_png(cfg._texture_generator, cfg._texture_name, **cfg._texture_kwargs)

    # Create OmniPBR material (built-in, always in MDL search path)
    omni.kit.commands.execute(
        "CreateMdlMaterialPrim",
        mtl_url="OmniPBR.mdl",
        mtl_name="OmniPBR",
        mtl_path=prim_path,
        select_new_prim=False,
    )

    shader_prim = stage.GetPrimAtPath(f"{prim_path}/Shader")

    tex_attr = shader_prim.GetAttribute("inputs:diffuse_texture")
    if not tex_attr:
        tex_attr = shader_prim.CreateAttribute("inputs:diffuse_texture", Sdf.ValueTypeNames.Asset)
    tex_attr.Set(Sdf.AssetPath(texture_path))

    # Enable UV projection so the texture tiles across the ground plane
    proj_attr = shader_prim.GetAttribute("inputs:project_uvw")
    if not proj_attr:
        proj_attr = shader_prim.CreateAttribute("inputs:project_uvw", Sdf.ValueTypeNames.Bool)
    proj_attr.Set(True)

    if cfg.texture_scale is not None:
        scale_attr = shader_prim.GetAttribute("inputs:texture_scale")
        if not scale_attr:
            scale_attr = shader_prim.CreateAttribute("inputs:texture_scale", Sdf.ValueTypeNames.Float2)
        scale_attr.Set(cfg.texture_scale)

    # Plastic-like reflectivity
    for attr_name, attr_value, attr_type in [
        ("inputs:reflection_roughness_constant", 0.9, Sdf.ValueTypeNames.Float),
        ("inputs:metallic_constant", 0.0, Sdf.ValueTypeNames.Float),
        ("inputs:specular_level", 0.0, Sdf.ValueTypeNames.Float),
    ]:
        attr = shader_prim.GetAttribute(attr_name)
        if not attr:
            attr = shader_prim.CreateAttribute(attr_name, attr_type)
        attr.Set(attr_value)

    return shader_prim


@configclass
class TexturedFloorCfg(VisualMaterialCfg):
    """A floor material that generates a procedural texture and applies it via OmniPBR."""

    func: Callable = _spawn_textured_omnipbr

    texture_scale: tuple[float, float] | None = None
    """UV scale for tiling. None uses the OmniPBR default."""

    # Internal fields set by factory functions below.
    _texture_generator: Callable[..., np.ndarray] = textures.checkerboard
    _texture_name: str = "checkerboard"
    _texture_kwargs: dict = {}  # noqa: RUF012


def checkerboard_white_material(
    colors: list[tuple[float, float, float]] | None = None,
    white_color: tuple[float, float, float] = (0.973, 0.941, 0.890),
    texture_scale: tuple[float, float] | None = None,
) -> TexturedFloorCfg:
    """Create a checkerboard floor material with ~50% white/cream tiles."""
    kwargs: dict = {"white_color": white_color}
    if colors is not None:
        kwargs["colors"] = colors
    return TexturedFloorCfg(
        _texture_generator=textures.checkerboard_white,
        _texture_name="checkerboard_white",
        _texture_kwargs=kwargs,
        texture_scale=texture_scale,
    )
