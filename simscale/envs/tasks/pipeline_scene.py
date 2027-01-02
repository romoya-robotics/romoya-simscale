"""Load an exported task scene with isolated start poses."""

from math import degrees
from random import Random

import numpy as np
from pxr import Gf, Usd, UsdGeom

from simscale.configs.pipeline_task import TaskSpec


def load_scene(task: TaskSpec, seed: int) -> Usd.Stage:
    with Usd.StageCacheContext(Usd.BlockStageCaches):
        stage = Usd.Stage.Open(str(task.scene_path))
        if errors := stage.GetCompositionErrors():  # pyright: ignore
            raise ValueError(f"{task.scene_path}: {errors[0]}")
        if task.start_poses:
            stage = Usd.Stage.Open(stage.Flatten())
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
    if not task.start_poses:
        return stage
    if root.IsInstance():
        root.SetInstanceable(False)
    starts = {root.GetChild(p.object_name).GetPath() for p in task.start_poses}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if instancer := UsdGeom.PointInstancer(prim):
            for path in instancer.GetPrototypesRel().GetForwardedTargets():
                if any(start.HasPrefix(path) for start in starts):
                    raise ValueError(f"cannot pose part of prototype {path}")
    rng = Random(seed)
    start = stage.GetStartTimeCode()
    for pose in task.start_poses:
        prim = root.GetChild(pose.object_name)
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            part = UsdGeom.Xformable(child)
            if child != prim and part and part.GetResetXformStack():
                raise ValueError(f"nested transform reset: {child.GetPath()}")
        obj = UsdGeom.Xformable(prim)
        world = obj.ComputeLocalToWorldTransform(start)
        if not (determinant := world.GetDeterminant()):
            raise ValueError(f"singular transform: {pose.object_name}")
        if determinant < 0 and pose.orientation_xyzw:
            raise ValueError(f"cannot orient mirrored {pose.object_name}")
        basis = world.ExtractRotationMatrix()
        bounds = zip(pose.min_position_m, pose.max_position_m, strict=True)
        position_m = Gf.Vec3d(*(rng.uniform(*b) for b in bounds))
        if pose.orientation_xyzw:
            x, y, z, w = pose.orientation_xyzw
            u, s, _ = np.linalg.svd(np.asarray(basis, dtype=float))
            stretch = Gf.Matrix3d(((u * s) @ u.T).tolist())
            basis = stretch * Gf.Matrix3d(Gf.Quatd(w, x, y, z))
        yaw_rad = rng.uniform(pose.min_yaw_rad, pose.max_yaw_rad)
        basis *= Gf.Matrix3d(Gf.Rotation(Gf.Vec3d.ZAxis(), degrees(yaw_rad)))
        goal = Gf.Matrix4d(basis, position_m)
        local = obj.GetLocalTransformation(start)
        local_target = goal * world.GetInverse() * local
        suffix = "taskStart"
        while prim.HasProperty(f"xformOp:transform:{suffix}"):
            suffix += "_"
        ops: list[UsdGeom.XformOp] = obj.GetOrderedXformOps()  # type: ignore
        offset = obj.AddTransformOp(opSuffix=suffix)
        offset.Set(local.GetInverse() * local_target)
        obj.SetXformOpOrder([offset, *ops], obj.GetResetXformStack())
        if not Gf.IsClose(obj.ComputeLocalToWorldTransform(start), goal, 1e-9):
            raise ValueError(f"failed to set pose: {pose.object_name}")
    return stage
