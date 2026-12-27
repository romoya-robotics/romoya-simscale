"""Internal OVRTX process serving camera captures from an Isaac Sim PhysX scene."""

import math
import sys
import traceback
from contextlib import ExitStack
from multiprocessing.connection import Connection

import numpy as np
import ovrtx
import ovstage
import torch
from isaaclab_ov.renderers.ovrtx_annotator_utils import build_semantic_id_to_labels
from isaaclab_ov.renderers.ovrtx_usd import create_scene_partition_attributes
from isaaclab_ov.stage import create_ovstage, xform_tensor_from_numpy
from pxr import Gf, Sdf, Usd, UsdGeom
from torch.multiprocessing.reductions import rebuild_cuda_tensor

from .camera_products import INTRINSIC_ATTRIBUTES, LENS_ATTRIBUTES, group_camera_products
from .ovrtx_scene import apply_matte_gate_trim, configure_render_product
from .profiles import resolve_ovrtx_profile
from .semantic_labels import decode_semantic_labels

_IMAGE_VARS = {
    "rgb": "LdrColor",
    "rgba": "LdrColor",
    "depth": "depth",
    "distance_to_image_plane": "depth",
    "semantic_segmentation": "semantic",
}

_GPU_CAMERA_TRANSFORMS = "omni:rtx:scene:hydra:readGPUCameraTransformsFromFabricInRenderDelegate"


class _Scene:
    """Own the detached USD scene, native product bindings and shared image buffers."""

    def __init__(self, filename, bodies, cameras, gpu, profile_name, antialiasing, product_layout):
        self.gpu = gpu
        torch.cuda.set_device(gpu)
        stage = Usd.Stage.CreateInMemory()
        stage.SetMetadata("upAxis", "Z")
        stage.SetMetadata("metersPerUnit", 1.0)
        stage.DefinePrim("/World").GetReferences().AddReference(filename, "/World")
        num_envs = max(c["num_envs"] for c in cameras.values())
        create_scene_partition_attributes(stage, num_envs)
        if resolve_ovrtx_profile(profile_name).matte_gate_trim:
            apply_matte_gate_trim(stage, num_envs)
        self.outputs = {}
        paths = list(bodies)
        indices = {path: i for i, path in enumerate(bodies)}
        cache = UsdGeom.XformCache()
        self.mounts = []
        self.parents = []
        for name, cfg in cameras.items():
            if len(cfg["paths"]) != cfg["num_envs"]:
                raise ValueError(f"Expected {cfg['num_envs']} camera prims, got {cfg['paths']}")
            cfg["lenses"] = []
            for index, path in enumerate(cfg["paths"]):
                prim = stage.GetPrimAtPath(path)
                if cfg["intrinsics"] is not None:
                    for attr, values in zip(INTRINSIC_ATTRIBUTES, cfg["intrinsics"], strict=True):
                        prim.GetAttribute(attr).Set(float(values[index]))
                lens = (prim.GetAttribute(attr).Get() for attr in LENS_ATTRIBUTES)
                cfg["lenses"].append(tuple(tuple(v) if isinstance(v, Gf.Vec2f) else v for v in lens))
                transform = np.asarray(cache.GetLocalToWorldTransform(prim))
                if cfg["local_poses"] is not None:
                    x, y, z, qx, qy, qz, qw = map(float, cfg["local_poses"][index])
                    mount = Gf.Matrix4d(1).SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
                    mount.SetTranslateOnly(Gf.Vec3d(x, y, z))
                    transform = np.asarray(mount) @ np.asarray(cache.GetParentToWorldTransform(prim))
                parent = prim.GetParent()
                while parent and str(parent.GetPath()) not in indices:
                    parent = parent.GetParent()
                # Root-mounted cameras use the identity appended to the rigid transform batch.
                self.parents.append(indices[str(parent.GetPath())] if parent else len(bodies))
                if parent:
                    transform = transform @ np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(parent)))
                self.mounts.append(transform)
                paths.append(path)
            self.outputs[name] = {key: rebuild_cuda_tensor(*handle) for key, handle in cfg["buffers"].items()}

        self.product_groups = {}
        for spans in group_camera_products(cameras, product_layout):
            first = spans[0]
            source = first.sensor
            cfg = cameras[source]
            start = first.environments.start
            scope = f"{source}_{start}" if start else source
            layer = Sdf.Layer.CreateAnonymous()
            layer.ImportFromString(cfg["product"])
            src = Sdf.Path("/" + source)
            dst = Sdf.Path("/" + scope)
            Sdf.CopySpec(layer, src, stage.GetRootLayer(), dst)
            product = stage.GetPrimAtPath(f"/{scope}/RenderProduct")
            if src != dst:
                variables = product.GetRelationship("orderedVars")
                variables.SetTargets([path.ReplacePrefix(src, dst) for path in variables.GetTargets()])
            camera_paths = [path for span in spans for path in cameras[span.sensor]["paths"][span.environments]]
            configure_render_product(product, camera_paths, profile_name, antialiasing)
            tile_count = len(camera_paths)
            cols = math.ceil(math.sqrt(tile_count))
            rows = math.ceil(tile_count / cols)
            product.GetAttribute("resolution").Set(Gf.Vec2i(cols * cfg["width"], rows * cfg["height"]))
            self.product_groups[scope] = (spans, rows, cols)

        # The USD snapshot already contains all environment instances and camera relationships.
        self.ordinal = 1
        with ExitStack() as resources:
            self.stage = resources.enter_context(create_ovstage("simscale.cameras"))
            dictionary = resources.enter_context(ovstage.PathDictionary(self.stage))
            # Renderer construction registers its USD schemas. Population freezes their defaults.
            self.renderer = ovrtx.Renderer(
                ovrtx.RendererConfig(
                    log_level="warn",
                    active_cuda_gpus=str(gpu),
                    read_gpu_transforms=True,
                    texture_streaming_mode=ovrtx.TextureStreamingMode.SYNCHRONOUS,
                )
            )
            resources.callback(self.renderer.destroy)
            settings = stage.DefinePrim("/Render/SimScaleSettings", "RenderSettings")
            settings.CreateAttribute(_GPU_CAMERA_TRANSFORMS, Sdf.ValueTypeNames.Bool).Set(False)
            stage.SetMetadata("renderSettingsPrimPath", str(settings.GetPath()))
            ovstage.population.open_usd_from_string(
                self.stage,
                stage.GetRootLayer().ExportToString(),
                ordinal=self.ordinal,
                domains=ovstage.PopulationDomain.RENDERING,
            )
            path_list = dictionary.create_path_list_from_strings(paths)
            resources.callback(dictionary.destroy_path_list, path_list)
            self.transforms = resources.enter_context(self.stage.query_from_path_list(path_list))
            self.stage.write_attribute(
                self.transforms,
                "omni:resetXformStack",
                ordinal=self.ordinal,
                tensors=np.ones(len(paths), dtype=np.bool_),
                is_array=False,
            ).wait()
            self.stage.advance_write_floor(ordinal=self.ordinal).wait()
            self.renderer.attach_ovstage(self.stage)
            self.resources = resources.pop_all()

    def render(self, names, bodies):
        """Apply world transforms, render all requested products and publish ready images."""
        requested = set(names)
        world = np.concatenate((bodies, np.eye(4)[None]))
        cameras = self.mounts @ world[self.parents]
        matrices = np.concatenate((bodies, cameras))
        self.ordinal += 1
        self.stage.write_attribute(
            self.transforms,
            "omni:xform",
            ordinal=self.ordinal,
            tensors=xform_tensor_from_numpy(matrices),
            is_array=False,
            semantic=ovstage.AttributeSemantic.MATRIX,
        ).wait()
        self.stage.advance_write_floor(ordinal=self.ordinal).wait()
        products = {
            f"/{scope}/RenderProduct"
            for scope, (spans, _, _) in self.product_groups.items()
            if any(span.sensor in requested for span in spans)
        }
        frames = self.renderer.step(products, 1 / 30, ordinal=self.ordinal)
        metadata = {}
        for scope, (spans, rows, cols) in self.product_groups.items():
            product_path = f"/{scope}/RenderProduct"
            if product_path not in products:
                continue
            frame = frames[product_path].frames[0]
            prefix = f"/{scope}/Vars/"
            for key, output in self.outputs[spans[0].sensor].items():
                # Linux CUDA stream waits can stall Vulkan submissions. Match Isaac
                # Lab's host-wait path, keeping ownership until the output copy ends.
                host_wait = sys.platform.startswith("linux")
                with frame.render_vars[prefix + _IMAGE_VARS[key]].map(
                    device=ovrtx.Device.CUDA, sync_stream=0 if host_wait else 1
                ) as buf:
                    if host_wait:
                        buf.wait()
                    tiled = torch.from_dlpack(buf)
                    _, height, width, _ = output.shape
                    if tiled.dtype != output.dtype:
                        tiled = tiled.view(output.dtype)
                    tiles = tiled.reshape(rows, height, cols, width, -1).permute(0, 2, 1, 3, 4)
                    tiles = tiles.reshape(-1, height, width, tiles.shape[-1])
                    for span in spans:
                        destination = self.outputs[span.sensor][key][span.environments]
                        destination.copy_(tiles[span.tiles, :, :, : destination.shape[-1]])
                    torch.cuda.current_stream().synchronize()
                if key == "semantic_segmentation":
                    with frame.render_vars[prefix + "SemanticIdMap"].map(device=ovrtx.Device.CPU) as mapping:
                        fields = ("id", "label_offsets", "label_data")
                        labels = decode_semantic_labels({name: np.from_dlpack(mapping[name]) for name in fields})
                    id_labels = build_semantic_id_to_labels(labels, colorize=False, device=f"cuda:{self.gpu}")
                    for span in spans:
                        info = metadata.setdefault(span.sensor, {key: {"idToLabels": id_labels}})
                        if info[key]["idToLabels"] != id_labels:
                            raise ValueError(f"Conflicting semantic ID maps for {span.sensor} in /{scope}")
        return metadata

    def close(self):
        self.resources.close()
        self.outputs.clear()


def serve(fd):
    """Handle serialized scene loads and synchronous captures until the owner disconnects."""
    scene = None
    with Connection(fd) as conn:
        try:
            while True:
                try:
                    command, *args = conn.recv()
                except EOFError:
                    break
                try:
                    if command == "load":
                        if scene is not None:
                            scene.close()
                            scene = None
                        scene = _Scene(*args)
                        result = None
                    elif command == "render":
                        result = scene.render(*args)
                    else:
                        raise ValueError(f"Unknown OVRTX command {command}")
                    conn.send((True, result))
                except Exception:  # noqa: BLE001 - propagate native and Python failures to the caller.
                    conn.send((False, traceback.format_exc()))
                    break
        finally:
            if scene is not None:
                scene.close()
