"""Prepare USD appearance and camera products for OVRTX.

These helpers modify only the worker's visual snapshot. They do not change the
live PhysX stage or require a running OVRTX renderer.
"""

from pxr import Gf, Sdf, Usd, UsdShade

from .profiles import resolve_ovrtx_profile


def configure_render_product(product, camera_paths, profile_name, antialiasing):
    """Configure one camera product before OVRTX populates the USD scene."""
    product.GetRelationship("camera").SetTargets(camera_paths)
    profile = resolve_ovrtx_profile(profile_name, antialiasing)
    # OVStage's RTX schema defaults ambient color to black. The task cameras
    # use a neutral 0.1 ambient with the intensity supplied by the render product.
    ambient = product.CreateAttribute("omni:rtx:rt:ambientLight:color", Sdf.ValueTypeNames.Color3f)
    if not ambient.HasAuthoredValueOpinion():
        ambient.Set(Gf.Vec3f(0.1))
    if profile.max_bounces is not None:
        product.CreateAttribute("omni:rtx:rendermode", Sdf.ValueTypeNames.Token).Set("RealTimePathTracing")
        product.CreateAttribute("omni:rtx:rtpt:maxBounces", Sdf.ValueTypeNames.UInt).Set(profile.max_bounces)
    if profile.use_path_splitting is not None:
        product.CreateAttribute("omni:rtx:rtpt:usePathSplitting", Sdf.ValueTypeNames.Bool).Set(profile.use_path_splitting)
    if profile.antialiasing:
        mode = {"Off": "none", "DLAA": "rtxaa"}.get(profile.antialiasing, profile.antialiasing.lower())
        product.CreateAttribute("omni:rtx:post:aa:op", Sdf.ValueTypeNames.Token).Set(mode)


def apply_matte_gate_trim(stage, num_envs):
    """Give the workstation gate matte gray trim in the balanced OVRTX profile.

    The workstation's aluminum shader has an emission intensity of 400, which
    produces bright stripes under OVRTX. The override applies to the render
    worker's visual snapshot.
    """
    for env_index in range(num_envs):
        root = stage.GetPrimAtPath(f"/World/envs/env_{env_index}/Workstation")
        if not root:
            continue
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdShade.Shader) or prim.GetName() != "Shader":
                continue
            if prim.GetParent().GetName() != "Aluminum_Scratched_Light_Bumpy":
                continue
            shader = UsdShade.Shader(prim)
            for name, value in (
                ("enable_emission", False),
                ("metallic_constant", 0.0),
                ("reflection_roughness_constant", 0.5),
                ("diffuse_color_constant", Gf.Vec3f(0.5)),
                ("emissive_color", Gf.Vec3f(0.0)),
                ("emissive_intensity", 0.0),
            ):
                shader_input = shader.GetInput(name)
                if shader_input:
                    shader_input.Set(value)
