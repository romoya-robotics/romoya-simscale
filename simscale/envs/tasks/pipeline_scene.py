"""Load an exported task scene with isolated start poses."""

from math import degrees
from random import Random

from pxr import Gf, Usd, UsdGeom

from simscale.configs.pipeline_task import TaskSpec


def load_scene(task: TaskSpec, seed: int) -> Usd.Stage:
    with Usd.StageCacheContext(Usd.BlockStageCaches):
        stage = Usd.Stage.Open(str(task.scene_path))
    get_errors = getattr(stage, "GetCompositionErrors", None)
    if get_errors is None:
        raise RuntimeError("OpenUSD cannot report scene composition errors")
    if errors := get_errors():
        raise ValueError(f"{task.scene_path}: {errors[0]}")
    for key, expected in (("metersPerUnit", 1), ("upAxis", "Z")):
        value = stage.GetMetadata(key)
        if not stage.HasAuthoredMetadata(key) or value != expected:
            raise ValueError(f"{task.scene_path}: invalid {key}={value!r}")
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError(f"{task.scene_path}: missing default prim")
    for name in task.objects:
        prim = root.GetChild(name)
        if not prim or not prim.IsActive() or not UsdGeom.Xformable(prim):
            raise ValueError(f"{task.scene_path}: invalid object {name}")

    stage.SetEditTarget(stage.GetSessionLayer())
    rng = Random(seed)
    start = stage.GetStartTimeCode()
    for pose in task.start_poses:
        obj = UsdGeom.Xformable(root.GetChild(pose.object_name))
        world = obj.ComputeLocalToWorldTransform(start)
        if not world.GetDeterminant():
            raise ValueError(f"singular transform: {pose.object_name}")
        transform = Gf.Transform(world)
        bounds = zip(pose.min_position_m, pose.max_position_m, strict=True)
        xyz = [rng.uniform(a, b) for a, b in bounds]
        transform.translation = Gf.Vec3d(*xyz)
        if pose.orientation_xyzw:
            x, y, z, w = pose.orientation_xyzw
            transform.rotation = Gf.Rotation(Gf.Quatd(w, x, y, z))
        yaw_rad = rng.uniform(pose.min_yaw_rad, pose.max_yaw_rad)
        transform.rotation *= Gf.Rotation(Gf.Vec3d.ZAxis(), degrees(yaw_rad))
        local = obj.GetLocalTransformation(start)
        target = transform.GetMatrix() * world.GetInverse() * local
        adjustment = obj.AddTransformOp(opSuffix="taskStart")
        adjustment.Set(local.GetInverse() * target)
        order = obj.GetXformOpOrderAttr()
        names = list[str](order.Get())
        names.insert(int(obj.GetResetXformStack()), names.pop())
        order.Set(names)
        if not Gf.IsClose(obj.ComputeLocalToWorldTransform(start),
                          transform.GetMatrix(), 1e-9):
            raise ValueError(f"failed to set pose: {pose.object_name}")
    return stage
