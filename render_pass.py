import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import traceback
from typing import List

import bpy
try:
    import cycles
except ImportError:
    cycles = None
import numpy as np

from .generator_process import Generator
from . import api
from . import image_utils

pass_inputs = [
    ('color', 'Color', 'Provide the scene color as input'),
    ('depth', 'Depth', 'Provide the Z pass as depth input'),
    ('color_depth', 'Color and Depth', 'Provide the scene color and depth as input'),
]

EEVEE_ENGINES = ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT')
SUPPORTED_RENDER_PASS_ENGINES = ('CYCLES', *EEVEE_ENGINES)
EEVEE_OUTPUT_IMAGE_NAME = "Dream Textures Output"
EEVEE_COMPOSITOR_NODE_NAME = "Dream Textures"
_NON_STILL_FORMATS = {'FFMPEG', 'AVI_JPEG', 'AVI_RAW'}
_LINEAR_OUTPUT_FORMATS = {'OPEN_EXR', 'OPEN_EXR_MULTILAYER', 'HDR'}

update_render_passes_original = cycles.CyclesRender.update_render_passes if cycles is not None else None
render_original = cycles.CyclesRender.render if cycles is not None else None
# del_original = cycles.CyclesRender.__del__

_eevee_suspend_depth = 0
_eevee_state = {
    "capture": None,
    "last_result": None,
    "cancelled": False,
    "frame_count": 0,
    "needs_recomposite": False,
    "recompositing": False,
    "init_ran": False,
    "video_buffer": None,
    "encoding_video": False,
    "scratch_save_image": None,
    "retired_images": [],
}


def _persistent(func):
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is not None and hasattr(handlers, "persistent"):
        return handlers.persistent(func)
    return func


@contextlib.contextmanager
def suspend_eevee_render_pass():
    """Temporarily disable Option A EEVEE render-pass hooks (e.g. during Option B pre-rendering)."""
    global _eevee_suspend_depth
    _eevee_suspend_depth += 1
    try:
        yield
    finally:
        _eevee_suspend_depth = max(0, _eevee_suspend_depth - 1)


def _normalize_depth_pass(raw_depth: np.ndarray) -> np.ndarray:
    d = np.asarray(raw_depth, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    masked = np.ma.masked_equal(d, d.max(), copy=False)
    if np.ma.count(masked) == 0:
        return np.zeros(d.shape, dtype=np.float32)
    valid_max = float(masked.max())
    if valid_max <= 0.0:
        return np.zeros(d.shape, dtype=np.float32)
    return (1.0 - np.interp(d, [0.0, valid_max], [0.0, 1.0])).astype(np.float32)


def _build_motion_vectors(
    vec_pass: np.ndarray,
    raw_depth: np.ndarray | None,
    size: tuple[int, int],
) -> np.ndarray:
    dx = vec_pass[..., 0]
    dy = -vec_pass[..., 1]
    if raw_depth is not None:
        raw_d = raw_depth[..., 0] if raw_depth.ndim == 3 else raw_depth
        mesh_mask = (raw_d < raw_d.max() * 0.999).astype(np.float32)
    else:
        mesh_mask = np.ones((size[1], size[0]), dtype=np.float32)
    return np.stack([dx, dy, mesh_mask], axis=-1).astype(np.float32)


def _run_dream_textures_generation(
    scene,
    size: tuple[int, int],
    get_combined,
    get_depth,
    has_combined,
    has_depth,
    get_vector_and_raw_depth,
    *,
    session_id: str = "render_pass",
    step_callback=None,
    test_break=None,
    update_stats=None,
) -> np.ndarray:
    if update_stats is not None:
        update_stats("Dream Textures", "Starting")

    prompt = scene.dream_textures_render_properties_prompt
    match scene.dream_textures_render_properties_pass_inputs:
        case 'color':
            task = api.ImageToImage(
                get_combined(),
                prompt.strength,
                True,
            )
        case 'depth':
            task = api.DepthToImage(
                get_depth(),
                None,
                prompt.strength,
            )
        case 'color_depth':
            task = api.DepthToImage(
                get_depth(),
                get_combined(),
                prompt.strength,
            )

    event = threading.Event()
    dream_pixels = None
    generation_error = None

    def _on_step(progress: List[api.GenerationResult]) -> bool:
        if test_break is not None and test_break():
            return False
        if step_callback is not None:
            return step_callback(progress)
        return True

    def _on_done(results: List[api.GenerationResult] | Exception):
        nonlocal dream_pixels, generation_error
        if isinstance(results, Exception):
            generation_error = results
        else:
            dream_pixels = results[-1].image
        event.set()

    backend: api.Backend = prompt.get_backend()
    generated_args: api.GenerationArguments = prompt.generate_args(bpy.context)
    generated_args.task = task
    generated_args.size = size

    temporal_props = getattr(scene, "dream_textures_temporal", None)
    if temporal_props is not None and temporal_props.enabled:
        ms = temporal_props.motion_source
        flow_source = None
        if ms in ("auto", "optical_flow", "hybrid"):
            if has_combined():
                flow_source = get_combined()[..., :3]
            elif has_depth():
                flow_source = np.repeat(get_depth()[..., None], 3, axis=-1).astype(np.float32)

        motion_vectors = None
        if ms in ("auto", "motion_vectors", "hybrid"):
            vec_pass, raw_depth = get_vector_and_raw_depth()
            if vec_pass is not None:
                motion_vectors = _build_motion_vectors(vec_pass, raw_depth, size)

        generated_args.temporal = temporal_props.to_config(
            scene,
            session_id=session_id,
            flow_source=flow_source,
            motion_vectors=motion_vectors,
            depth=get_depth() if (temporal_props.depth_weighting and has_depth()) else None,
        )

    if update_stats is not None:
        update_stats("Dream Textures", "Generating...")

    future = backend.generate(
        generated_args,
        step_callback=_on_step,
        callback=_on_done,
    )

    if threading.current_thread() == threading.main_thread() and future is not None:
        while not future._done_event.wait(timeout=0.2):
            if test_break is not None and test_break():
                future.cancel()
                raise InterruptedError("Render cancelled")
        results = future.result(last_only=True)
        dream_pixels = results[-1].image
    else:
        while not event.wait(timeout=0.2):
            if test_break is not None and test_break():
                if future is not None:
                    future.cancel()
                raise InterruptedError("Render cancelled")
        if generation_error is not None:
            raise generation_error

    return dream_pixels


def _is_eevee_render_pass_active(scene) -> bool:
    return (
        _eevee_suspend_depth == 0
        and scene is not None
        and scene.render.engine in EEVEE_ENGINES
        and bool(getattr(scene, "dream_textures_render_properties_enabled", False))
    )


def _get_active_view_layer(scene):
    ctx_vl = getattr(bpy.context, "view_layer", None)
    if ctx_vl is not None:
        ctx_scene = getattr(bpy.context, "scene", None)
        if ctx_scene is None or ctx_scene == scene:
            return ctx_vl
    view_layers = getattr(scene, "view_layers", None)
    if view_layers and len(view_layers) > 0:
        return view_layers[0]
    return None


def _setup_eevee_compositor_capture(scene) -> dict:
    temp_dir = tempfile.mkdtemp(prefix="dt_eevee_pass_")
    is_blender_5 = hasattr(scene, "compositing_node_group")

    prev_use_compositing = bool(scene.render.use_compositing)
    prev_group = scene.compositing_node_group if is_blender_5 else None
    prev_use_nodes = None if is_blender_5 else bool(scene.use_nodes)

    created_group = False
    added_nodes = []
    added_links = []
    tree = None

    try:
        scene.render.use_compositing = True
        view_layer = _get_active_view_layer(scene)

        def _configure_rlayers(rl_node):
            if hasattr(rl_node, "scene"):
                rl_node.scene = scene
            if view_layer is not None and hasattr(rl_node, "layer"):
                try:
                    rl_node.layer = view_layer.name
                except Exception:
                    pass

        if is_blender_5:
            tree = scene.compositing_node_group
            if tree is None:
                tree = bpy.data.node_groups.new("_DreamTexturesEeveeCapture", type="CompositorNodeTree")
                scene.compositing_node_group = tree
                created_group = True
                rl = tree.nodes.new("CompositorNodeRLayers")
                _configure_rlayers(rl)
                group_out = tree.nodes.new("NodeGroupOutput")
                tree.interface.new_socket(
                    name="Image",
                    in_out='OUTPUT',
                    socket_type='NodeSocketColor',
                )
                group_in = group_out.inputs.get("Image") if hasattr(group_out.inputs, "get") else None
                if group_in is None and len(group_out.inputs) > 0:
                    group_in = group_out.inputs[0]
                if "Image" in rl.outputs and group_in is not None:
                    tree.links.new(rl.outputs["Image"], group_in)
            else:
                rl = next(
                    (
                        n for n in tree.nodes
                        if getattr(n, "bl_idname", "") == "CompositorNodeRLayers"
                        and (getattr(n, "scene", None) in (None, scene))
                    ),
                    None,
                )
                if rl is None:
                    rl = tree.nodes.new("CompositorNodeRLayers")
                    _configure_rlayers(rl)
                    added_nodes.append(rl)
        else:
            scene.use_nodes = True
            tree = scene.node_tree
            rl = next(
                (
                    n for n in tree.nodes
                    if getattr(n, "bl_idname", "") == "CompositorNodeRLayers"
                    and (getattr(n, "scene", None) in (None, scene))
                ),
                None,
            )
            if rl is None:
                rl = tree.nodes.new("CompositorNodeRLayers")
                _configure_rlayers(rl)
                added_nodes.append(rl)
            if not prev_use_nodes:
                comp = next(
                    (n for n in tree.nodes if getattr(n, "bl_idname", "") == "CompositorNodeComposite"),
                    None,
                )
                if comp is None:
                    comp = tree.nodes.new("CompositorNodeComposite")
                    added_nodes.append(comp)
                    if "Image" in rl.outputs and "Image" in comp.inputs:
                        added_links.append(tree.links.new(rl.outputs["Image"], comp.inputs["Image"]))

        file_out = tree.nodes.new("CompositorNodeOutputFile")
        added_nodes.append(file_out)
        if hasattr(file_out.format, "media_type"):
            try:
                file_out.format.media_type = 'IMAGE'
            except (TypeError, ValueError):
                pass
        file_out.format.file_format = 'OPEN_EXR'
        file_out.format.color_depth = '32'
        file_out.format.color_mode = 'RGBA'

        if hasattr(file_out, "directory"):
            file_out.directory = temp_dir
            if hasattr(file_out, "file_name"):
                file_out.file_name = ""
        else:
            file_out.base_path = temp_dir

        if hasattr(file_out, "file_output_items"):
            file_out.file_output_items.clear()
        else:
            file_out.file_slots.clear()

        captured_passes = set()

        def _add_capture_slot(rl_socket, prefix: str):
            if hasattr(file_out, "file_output_items"):
                item = file_out.file_output_items.new('RGBA', prefix)
                target_name = getattr(item, "name", prefix)
                target_input = file_out.inputs.get(target_name) if hasattr(file_out.inputs, "get") else None
                if target_input is None:
                    target_input = file_out.inputs[len(file_out.file_output_items) - 1]
                added_links.append(tree.links.new(rl_socket, target_input))
            else:
                file_out.file_slots.new(f"{prefix}_")
                added_links.append(tree.links.new(rl_socket, file_out.inputs[-1]))
            captured_passes.add(prefix)

        if "Image" in rl.outputs:
            _add_capture_slot(rl.outputs["Image"], "dt_combined")

        temporal_props = getattr(scene, "dream_textures_temporal", None)
        temporal_enabled = temporal_props is not None and bool(temporal_props.enabled)
        need_depth = scene.dream_textures_render_properties_pass_inputs != 'color' or temporal_enabled
        if (
            need_depth
            and view_layer is not None
            and view_layer.use_pass_z
            and "Depth" in rl.outputs
            and getattr(rl.outputs["Depth"], "enabled", True)
        ):
            _add_capture_slot(rl.outputs["Depth"], "dt_depth")

        if (
            temporal_enabled
            and temporal_props.motion_source in ("auto", "motion_vectors", "hybrid")
            and view_layer is not None
            and view_layer.use_pass_vector
            and "Vector" in rl.outputs
            and getattr(rl.outputs["Vector"], "enabled", True)
        ):
            _add_capture_slot(rl.outputs["Vector"], "dt_vector")

        return {
            "scene": scene,
            "temp_dir": temp_dir,
            "tree": tree,
            "created_group": created_group,
            "prev_group": prev_group,
            "prev_use_compositing": prev_use_compositing,
            "prev_use_nodes": prev_use_nodes,
            "added_nodes": added_nodes,
            "added_links": added_links,
            "captured_passes": captured_passes,
            "frame": int(scene.frame_current),
        }
    except Exception:
        _restore_eevee_compositor_capture({
            "scene": scene,
            "tree": tree,
            "created_group": created_group,
            "prev_group": prev_group,
            "prev_use_compositing": prev_use_compositing,
            "prev_use_nodes": prev_use_nodes,
            "added_nodes": added_nodes,
            "added_links": added_links,
        })
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def _restore_eevee_compositor_capture(state: dict):
    if not state:
        return
    scene = state.get("scene")
    tree = state.get("tree")
    created_group = state.get("created_group", False)

    if tree is not None and not created_group:
        for link in list(state.get("added_links", [])):
            try:
                tree.links.remove(link)
            except Exception:
                pass
        for node in list(state.get("added_nodes", [])):
            try:
                tree.nodes.remove(node)
            except Exception:
                pass
        state["added_links"] = []
        state["added_nodes"] = []

    if scene is not None:
        if hasattr(scene, "compositing_node_group"):
            try:
                scene.compositing_node_group = state.get("prev_group")
            except Exception:
                pass
        elif state.get("prev_use_nodes") is not None:
            try:
                scene.use_nodes = state["prev_use_nodes"]
            except Exception:
                pass

        if state.get("prev_use_compositing") is not None:
            try:
                scene.render.use_compositing = state["prev_use_compositing"]
            except Exception:
                pass

    if created_group and tree is not None:
        try:
            bpy.data.node_groups.remove(tree)
        except Exception:
            pass
        state["tree"] = None


def _cleanup_eevee_capture_state():
    capture = _eevee_state.get("capture")
    _eevee_state["capture"] = None
    if capture is not None:
        try:
            _restore_eevee_compositor_capture(capture)
        finally:
            temp_dir = capture.get("temp_dir")
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)


def _cleanup_eevee_video_buffer(video_buffer=None):
    if video_buffer is None:
        video_buffer = _eevee_state.get("video_buffer")
        _eevee_state["video_buffer"] = None
    if video_buffer is not None:
        video_dir = video_buffer.get("dir")
        if video_dir:
            shutil.rmtree(video_dir, ignore_errors=True)


def _find_captured_exr(temp_dir: str, prefix: str, frame: int | None = None) -> str | None:
    if not temp_dir or not os.path.isdir(temp_dir):
        return None
    entries = os.listdir(temp_dir)
    lower_map = {name.lower(): name for name in entries}

    if frame is not None:
        frame_tag = f"-{abs(frame):04d}" if frame < 0 else f"{frame:04d}"
        for candidate in (
            f"{prefix}{frame_tag}.exr",
            f"{prefix}_{frame_tag}.exr",
            f"{prefix}{frame}.exr",
            f"{prefix}_{frame}.exr",
        ):
            match = lower_map.get(candidate.lower())
            if match is not None:
                return os.path.join(temp_dir, match)

    for candidate in (f"{prefix}.exr", f"{prefix}_.exr"):
        match = lower_map.get(candidate.lower())
        if match is not None:
            return os.path.join(temp_dir, match)

    prefix_lower = prefix.lower()
    matches = sorted(
        name for name in entries
        if name.lower().startswith(prefix_lower) and name.lower().endswith(".exr")
    )
    if matches:
        return os.path.join(temp_dir, matches[-1])
    return None


def _is_valid_bpy_image(img) -> bool:
    if img is None:
        return False
    try:
        name = img.name
    except ReferenceError:
        return False
    return bpy.data.images.get(name) == img


def _cleanup_eevee_scratch_images():
    to_remove = []
    img = _eevee_state.get("scratch_save_image")
    _eevee_state["scratch_save_image"] = None
    if img is not None:
        to_remove.append(img)
    retired = _eevee_state.get("retired_images")
    if retired:
        to_remove.extend(retired)
        _eevee_state["retired_images"] = []
    for img in to_remove:
        if _is_valid_bpy_image(img):
            try:
                bpy.data.images.remove(img)
            except Exception:
                pass


def _get_eevee_scratch_save_image(width: int, height: int, float_buffer: bool):
    img = _eevee_state.get("scratch_save_image")
    if _is_valid_bpy_image(img):
        if (
            img.size[0] == width
            and img.size[1] == height
            and bool(img.is_float) == bool(float_buffer)
        ):
            return img
        _eevee_state.setdefault("retired_images", []).append(img)
    img = bpy.data.images.new(
        "_DreamTexturesEeveeSave",
        width=width,
        height=height,
        alpha=True,
        float_buffer=float_buffer,
    )
    _eevee_state["scratch_save_image"] = img
    return img


def _prepare_eevee_output_image(scene, size: tuple[int, int]):
    width, height = size
    existing = bpy.data.images.get(EEVEE_OUTPUT_IMAGE_NAME)
    replaced = False
    if existing is not None and existing.type in ("RENDER_RESULT", "COMPOSITING"):
        existing = None
        replaced = True
    elif existing is not None and (existing.size[0] != width or existing.size[1] != height):
        try:
            existing.scale(width, height)
        except Exception:
            _eevee_state.setdefault("retired_images", []).append(existing)
            existing = None
            replaced = True
    if existing is None:
        existing = bpy.data.images.new(
            EEVEE_OUTPUT_IMAGE_NAME,
            width=width,
            height=height,
            alpha=True,
        )
        try:
            existing.colorspace_settings.name = "sRGB"
        except Exception:
            pass
    if replaced:
        tree = _get_scene_compositor_tree(scene, create_if_missing=False)
        if tree is not None:
            has_node = any(
                getattr(n, "bl_idname", "") == "CompositorNodeImage"
                and (
                    getattr(n, "name", "") == EEVEE_COMPOSITOR_NODE_NAME
                    or getattr(n, "label", "") == EEVEE_COMPOSITOR_NODE_NAME
                )
                for n in tree.nodes
            )
            if has_node:
                ensure_eevee_compositor_node(scene, image=existing, create_tree_if_missing=False)
    return existing


def _load_exr_pass(path: str) -> np.ndarray:
    try:
        import OpenImageIO as oiio
        inp = oiio.ImageInput.open(path)
        if inp is not None:
            try:
                pixels = inp.read_image("float")
            finally:
                inp.close()
            if pixels is not None:
                return image_utils.rgba(np.asarray(pixels, dtype=np.float32))
    except ImportError:
        pass
    img = bpy.data.images.load(path, check_existing=False)
    _eevee_state.setdefault("retired_images", []).append(img)
    return image_utils.bpy_to_np(img, color_space=None, top_to_bottom=True)


def _save_eevee_frame_png(dream_pixels: np.ndarray, out_path: str):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    pixels = image_utils.rgba(image_utils.to_dtype(dream_pixels, np.float32))
    try:
        from PIL import Image
        rgba_u8 = np.rint(np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(rgba_u8, mode="RGBA").save(out_path)
        return
    except ImportError:
        pass
    height, width = pixels.shape[:2]
    temp_img = _get_eevee_scratch_save_image(width, height, float_buffer=False)
    temp_img.colorspace_settings.name = "sRGB"
    bottom_to_top = np.flipud(pixels).astype(np.float32, copy=False)
    temp_img.pixels.foreach_set(bottom_to_top.ravel())
    temp_img.filepath_raw = out_path
    temp_img.file_format = 'PNG'
    temp_img.save()


_FFMPEG_VIDEO_PROPS = (
    "format",
    "codec",
    "constant_rate_factor",
    "custom_constant_rate_factor",
    "ffmpeg_preset",
    "ffmpeg_prores_profile",
    "video_bitrate",
    "minrate",
    "maxrate",
    "muxrate",
    "gopsize",
    "max_b_frames",
    "use_max_b_frames",
    "buffersize",
    "packetsize",
    "use_autosplit",
    "use_lossless_output",
)


def _snapshot_video_encode_config(scene) -> dict:
    render = scene.render
    image_settings = render.image_settings
    ffmpeg_cfg = {}
    if hasattr(render, "ffmpeg") and image_settings.file_format == 'FFMPEG':
        ffmpeg = render.ffmpeg
        for prop in _FFMPEG_VIDEO_PROPS:
            if hasattr(ffmpeg, prop):
                ffmpeg_cfg[prop] = getattr(ffmpeg, prop)
    return {
        "resolution_x": int(render.resolution_x),
        "resolution_y": int(render.resolution_y),
        "resolution_percentage": int(render.resolution_percentage),
        "pixel_aspect_x": float(render.pixel_aspect_x),
        "pixel_aspect_y": float(render.pixel_aspect_y),
        "fps": int(render.fps),
        "fps_base": float(render.fps_base),
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "frame_step": int(scene.frame_step),
        "filepath": bpy.path.abspath(render.filepath) if render.filepath else "",
        "use_file_extension": bool(render.use_file_extension),
        "use_overwrite": bool(render.use_overwrite),
        "media_type": getattr(image_settings, "media_type", None),
        "file_format": image_settings.file_format,
        "quality": int(getattr(image_settings, "quality", 90)),
        "ffmpeg": ffmpeg_cfg,
    }


def _build_video_frame_files(video_buffer: dict, config: dict) -> list[str]:
    captured_frames = sorted(video_buffer.get("frames", []), key=lambda item: item[0])
    if not captured_frames:
        return []
    frame_map = {frame: fname for frame, fname in captured_frames}
    frame_start = int(config["frame_start"])
    frame_end = int(config["frame_end"])
    frame_files = []
    last_fname = captured_frames[0][1]
    for f in range(frame_start, frame_end + 1):
        if f in frame_map:
            last_fname = frame_map[f]
        frame_files.append(last_fname)
    return frame_files


_VIDEO_ENCODE_SUBPROCESS_SCRIPT = """import json, os, sys
import bpy

job_path = sys.argv[sys.argv.index("--") + 1]
with open(job_path, "r", encoding="utf-8") as fh:
    job = json.load(fh)

video_dir = job["video_dir"]
frame_files = job["frame_files"]
config = job["config"]

enc_scene = bpy.data.scenes.new("_DreamTexturesEeveeVideoEncode")
enc_render = enc_scene.render
enc_render.resolution_x = config["resolution_x"]
enc_render.resolution_y = config["resolution_y"]
enc_render.resolution_percentage = config["resolution_percentage"]
enc_render.pixel_aspect_x = config["pixel_aspect_x"]
enc_render.pixel_aspect_y = config["pixel_aspect_y"]
enc_render.fps = config["fps"]
enc_render.fps_base = config["fps_base"]
enc_scene.frame_start = int(config["frame_start"])
enc_scene.frame_end = int(config["frame_end"])
enc_scene.frame_step = int(config["frame_step"])
enc_render.use_sequencer = True
enc_render.use_compositing = False
enc_render.filepath = config["filepath"]
enc_render.use_file_extension = config["use_file_extension"]
enc_render.use_overwrite = config["use_overwrite"]

enc_img_settings = enc_render.image_settings
if config["media_type"] is not None and hasattr(enc_img_settings, "media_type"):
    enc_img_settings.media_type = config["media_type"]
enc_img_settings.file_format = config["file_format"]
if hasattr(enc_img_settings, "quality"):
    try:
        enc_img_settings.quality = config["quality"]
    except (TypeError, ValueError):
        pass

if config["file_format"] == "FFMPEG" and hasattr(enc_render, "ffmpeg"):
    enc_ffmpeg = enc_render.ffmpeg
    for prop, val in config["ffmpeg"].items():
        try:
            setattr(enc_ffmpeg, prop, val)
        except (TypeError, ValueError):
            pass
    try:
        enc_ffmpeg.audio_codec = "NONE"
    except (TypeError, ValueError):
        pass

enc_scene.display_settings.display_device = "sRGB"
enc_scene.view_settings.view_transform = "Standard"
enc_scene.view_settings.look = "None"
enc_scene.view_settings.exposure = 0.0
enc_scene.view_settings.gamma = 1.0

enc_scene.sequence_editor_create()
se = enc_scene.sequence_editor
strips = se.strips if hasattr(se, "strips") else se.sequences
strip = strips.new_image(
    name="DreamTexturesFrames",
    filepath=os.path.join(video_dir, frame_files[0]),
    channel=1,
    frame_start=int(config["frame_start"]),
)
for fname in frame_files[1:]:
    strip.elements.append(fname)

bpy.ops.render.render("EXEC_DEFAULT", animation=True, scene=enc_scene.name)
"""


def _encode_eevee_video_via_subprocess(video_buffer: dict, config: dict):
    try:
        video_dir = video_buffer.get("dir", "")
        frame_files = _build_video_frame_files(video_buffer, config)
        if not video_dir or not frame_files:
            return
        job_path = os.path.join(video_dir, "encode_job.json")
        script_path = os.path.join(video_dir, "encode_job.py")
        with open(job_path, "w", encoding="utf-8") as fh:
            json.dump(
                {"video_dir": video_dir, "frame_files": frame_files, "config": config},
                fh,
            )
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(_VIDEO_ENCODE_SUBPROCESS_SCRIPT)
        subprocess.run(
            [
                bpy.app.binary_path,
                "--background",
                "--factory-startup",
                "--python",
                script_path,
                "--",
                job_path,
            ],
            check=True,
        )
    except Exception:
        traceback.print_exc()
    finally:
        _cleanup_eevee_video_buffer(video_buffer)
        _eevee_state["encoding_video"] = False


def _encode_eevee_video_from_buffer(video_buffer: dict, config: dict):
    enc_scene = None
    try:
        video_dir = video_buffer.get("dir", "")
        frame_files = _build_video_frame_files(video_buffer, config)
        if not video_dir or not frame_files:
            return

        frame_start = int(config["frame_start"])
        frame_end = int(config["frame_end"])

        with suspend_eevee_render_pass():
            enc_scene = bpy.data.scenes.new("_DreamTexturesEeveeVideoEncode")
            enc_render = enc_scene.render
            enc_render.resolution_x = config["resolution_x"]
            enc_render.resolution_y = config["resolution_y"]
            enc_render.resolution_percentage = config["resolution_percentage"]
            enc_render.pixel_aspect_x = config["pixel_aspect_x"]
            enc_render.pixel_aspect_y = config["pixel_aspect_y"]
            enc_render.fps = config["fps"]
            enc_render.fps_base = config["fps_base"]
            enc_scene.frame_start = frame_start
            enc_scene.frame_end = frame_end
            enc_scene.frame_step = int(config["frame_step"])
            enc_render.use_sequencer = True
            enc_render.use_compositing = False
            enc_render.filepath = config["filepath"]
            enc_render.use_file_extension = config["use_file_extension"]
            enc_render.use_overwrite = config["use_overwrite"]

            enc_img_settings = enc_render.image_settings
            if config["media_type"] is not None and hasattr(enc_img_settings, "media_type"):
                enc_img_settings.media_type = config["media_type"]
            enc_img_settings.file_format = config["file_format"]
            if hasattr(enc_img_settings, "quality"):
                try:
                    enc_img_settings.quality = config["quality"]
                except (TypeError, ValueError):
                    pass

            if config["file_format"] == 'FFMPEG' and hasattr(enc_render, "ffmpeg"):
                enc_ffmpeg = enc_render.ffmpeg
                for prop, val in config["ffmpeg"].items():
                    try:
                        setattr(enc_ffmpeg, prop, val)
                    except (TypeError, ValueError):
                        pass
                try:
                    enc_ffmpeg.audio_codec = 'NONE'
                except (TypeError, ValueError):
                    pass

            # Avoid double view-transform (e.g. AgX) on already tone-mapped sRGB frames.
            enc_scene.display_settings.display_device = 'sRGB'
            enc_scene.view_settings.view_transform = 'Standard'
            enc_scene.view_settings.look = 'None'
            enc_scene.view_settings.exposure = 0.0
            enc_scene.view_settings.gamma = 1.0

            enc_scene.sequence_editor_create()
            se = enc_scene.sequence_editor
            strips = se.strips if hasattr(se, "strips") else se.sequences
            strip = strips.new_image(
                name="DreamTexturesFrames",
                filepath=os.path.join(video_dir, frame_files[0]),
                channel=1,
                frame_start=frame_start,
            )
            for fname in frame_files[1:]:
                strip.elements.append(fname)

            bpy.ops.render.render('EXEC_DEFAULT', animation=True, scene=enc_scene.name)
    except Exception:
        traceback.print_exc()
    finally:
        if enc_scene is not None:
            try:
                bpy.data.scenes.remove(enc_scene)
            except Exception:
                pass
        _cleanup_eevee_video_buffer(video_buffer)
        _eevee_state["encoding_video"] = False


def _schedule_or_run_eevee_video_encode(video_buffer: dict, config: dict):
    _eevee_state["encoding_video"] = True
    if getattr(getattr(bpy, "app", None), "background", False):
        _encode_eevee_video_via_subprocess(video_buffer, config)
        return

    def _encode_once():
        _encode_eevee_video_from_buffer(video_buffer, config)
        return None

    bpy.app.timers.register(_encode_once, first_interval=0.05)


def _save_eevee_output_to_disk(dream_pixels: np.ndarray, scene):
    fmt = scene.render.image_settings.file_format
    if fmt in _NON_STILL_FORMATS:
        return

    out_path = bpy.path.abspath(scene.render.frame_path(frame=scene.frame_current))
    if fmt == 'PNG':
        _save_eevee_frame_png(dream_pixels, out_path)
        return
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    is_linear = fmt in _LINEAR_OUTPUT_FORMATS
    pixels = image_utils.rgba(image_utils.to_dtype(dream_pixels, np.float32))
    if is_linear:
        pixels = image_utils.scene_color_transform(pixels, scene=scene, inverse=True, color_space="sRGB")

    height, width = pixels.shape[:2]
    temp_img = _get_eevee_scratch_save_image(width, height, float_buffer=is_linear)
    target_cs = "Linear" if is_linear else "sRGB"
    try:
        temp_img.colorspace_settings.name = target_cs
    except TypeError:
        if target_cs == "Linear":
            temp_img.colorspace_settings.name = "Linear Rec.709"
        else:
            raise
    bottom_to_top = np.flipud(pixels).astype(np.float32, copy=False)
    temp_img.pixels.foreach_set(bottom_to_top.ravel())
    temp_img.filepath_raw = out_path
    temp_img.file_format = fmt
    temp_img.save()


def _get_scene_compositor_tree(scene, create_if_missing: bool = False):
    is_blender_5 = hasattr(scene, "compositing_node_group")
    if is_blender_5:
        tree = scene.compositing_node_group
        if tree is not None or not create_if_missing:
            return tree
        scene.render.use_compositing = True
        tree = bpy.data.node_groups.new("Compositing", type="CompositorNodeTree")
        scene.compositing_node_group = tree
        rl = tree.nodes.new("CompositorNodeRLayers")
        if hasattr(rl, "scene"):
            rl.scene = scene
        view_layer = _get_active_view_layer(scene)
        if view_layer is not None and hasattr(rl, "layer"):
            try:
                rl.layer = view_layer.name
            except Exception:
                pass
        group_out = tree.nodes.new("NodeGroupOutput")
        if hasattr(group_out, "location"):
            group_out.location = (400, 0)
        tree.interface.new_socket(
            name="Image",
            in_out='OUTPUT',
            socket_type='NodeSocketColor',
        )
        group_in = group_out.inputs.get("Image") if hasattr(group_out.inputs, "get") else None
        if group_in is None and len(group_out.inputs) > 0:
            group_in = group_out.inputs[0]
        if "Image" in rl.outputs and group_in is not None:
            tree.links.new(rl.outputs["Image"], group_in)
        return tree

    if not getattr(scene, "use_nodes", False):
        if not create_if_missing:
            return None
        scene.render.use_compositing = True
        scene.use_nodes = True
    tree = getattr(scene, "node_tree", None)
    if tree is None:
        return None
    if create_if_missing:
        rl = next(
            (n for n in tree.nodes if getattr(n, "bl_idname", "") == "CompositorNodeRLayers"),
            None,
        )
        if rl is None:
            rl = tree.nodes.new("CompositorNodeRLayers")
            if hasattr(rl, "scene"):
                rl.scene = scene
            view_layer = _get_active_view_layer(scene)
            if view_layer is not None and hasattr(rl, "layer"):
                try:
                    rl.layer = view_layer.name
                except Exception:
                    pass
        comp = next(
            (n for n in tree.nodes if getattr(n, "bl_idname", "") == "CompositorNodeComposite"),
            None,
        )
        if comp is None:
            comp = tree.nodes.new("CompositorNodeComposite")
            if "Image" in rl.outputs and "Image" in comp.inputs:
                tree.links.new(rl.outputs["Image"], comp.inputs["Image"])
    return tree


def ensure_eevee_compositor_node(scene, image=None, *, create_tree_if_missing: bool = False):
    """Ensure a 'Dream Textures' Image node exists in the scene Compositor and points to the EEVEE output image."""
    out_img = image or bpy.data.images.get(EEVEE_OUTPUT_IMAGE_NAME)
    if out_img is None:
        scale = getattr(scene.render, "resolution_percentage", 100) / 100.0
        size_x = max(1, int(scene.render.resolution_x * scale))
        size_y = max(1, int(scene.render.resolution_y * scale))
        out_img = bpy.data.images.new(
            EEVEE_OUTPUT_IMAGE_NAME,
            width=size_x,
            height=size_y,
            alpha=True,
        )
        try:
            out_img.colorspace_settings.name = 'sRGB'
        except Exception:
            pass

    tree = _get_scene_compositor_tree(scene, create_if_missing=create_tree_if_missing)
    if tree is None:
        return None

    matching = [
        n for n in tree.nodes
        if getattr(n, "bl_idname", "") == "CompositorNodeImage"
        and (
            getattr(n, "name", "") == EEVEE_COMPOSITOR_NODE_NAME
            or getattr(n, "label", "") == EEVEE_COMPOSITOR_NODE_NAME
            or (getattr(n, "image", None) is not None and getattr(n.image, "name", "") == EEVEE_OUTPUT_IMAGE_NAME)
        )
    ]

    if not matching:
        node = tree.nodes.new("CompositorNodeImage")
        node.name = EEVEE_COMPOSITOR_NODE_NAME
        node.label = EEVEE_COMPOSITOR_NODE_NAME
        rl = next(
            (n for n in tree.nodes if getattr(n, "bl_idname", "") == "CompositorNodeRLayers"),
            None,
        )
        if hasattr(node, "location"):
            if rl is not None and hasattr(rl, "location"):
                node.location = (rl.location.x, rl.location.y - 320)
            else:
                node.location = (-200, -320)
        matching = [node]

    for node in matching:
        node.image = out_img
        if hasattr(node, "update"):
            try:
                node.update()
            except Exception:
                pass

    if hasattr(out_img, "update"):
        try:
            out_img.update()
        except Exception:
            pass
    if hasattr(tree, "update_tag"):
        try:
            tree.update_tag()
        except Exception:
            pass

    wm = getattr(getattr(bpy, "context", None), "window_manager", None)
    if wm is not None:
        for window in getattr(wm, "windows", ()):
            screen = getattr(window, "screen", None)
            if screen is None:
                continue
            for area in getattr(screen, "areas", ()):
                if getattr(area, "type", None) in ('NODE_EDITOR', 'IMAGE_EDITOR'):
                    try:
                        area.tag_redraw()
                    except Exception:
                        pass

    return matching[0]


def _compositor_node_is_linked(node) -> bool:
    if node is None:
        return False
    outputs = getattr(node, "outputs", ())
    sockets = outputs.values() if isinstance(outputs, dict) else outputs
    return any(bool(getattr(sock, "is_linked", False)) for sock in sockets)


def _schedule_eevee_recomposite(scene):
    if getattr(getattr(bpy, "app", None), "background", False) or _eevee_state.get("recompositing", False):
        return
    _eevee_state["recompositing"] = True

    def _recomposite_once():
        try:
            with suspend_eevee_render_pass():
                bpy.ops.render.render()
        except Exception:
            traceback.print_exc()
        finally:
            _eevee_state["recompositing"] = False
        return None

    bpy.app.timers.register(_recomposite_once, first_interval=0.05)


def _validate_eevee_resolution(scene) -> tuple[int, int] | None:
    scale = scene.render.resolution_percentage / 100.0
    size_x = int(scene.render.resolution_x * scale)
    size_y = int(scene.render.resolution_y * scale)
    if size_x % 64 != 0 or size_y % 64 != 0:
        print(
            f"Dream Textures EEVEE Pass: Image dimensions must be multiples of 64 "
            f"(e.g. 512x512, 512x768), closest is {round(size_x / 64) * 64}x{round(size_y / 64) * 64}"
        )
        return None
    return (size_x, size_y)


@_persistent
def _eevee_render_init(scene, depsgraph=None):
    _cleanup_eevee_capture_state()
    _cleanup_eevee_video_buffer()
    _cleanup_eevee_scratch_images()
    _eevee_state["frame_count"] = 0
    _eevee_state["needs_recomposite"] = False
    _eevee_state["cancelled"] = False
    _eevee_state["last_result"] = None
    _eevee_state["init_ran"] = True
    if not _is_eevee_render_pass_active(scene):
        return
    size = _validate_eevee_resolution(scene)
    if size is None:
        return
    _prepare_eevee_output_image(scene, size)
    _eevee_state["capture"] = _setup_eevee_compositor_capture(scene)
    if (
        scene.render.image_settings.file_format in _NON_STILL_FORMATS
        and getattr(scene, "dream_textures_eevee_overwrite_output", True)
    ):
        _eevee_state["video_buffer"] = {
            "dir": tempfile.mkdtemp(prefix="dt_eevee_video_"),
            "frames": [],
        }


@_persistent
def _eevee_render_pre(scene, depsgraph=None):
    if not _is_eevee_render_pass_active(scene):
        return
    if _eevee_state.get("capture") is None and not _eevee_state.get("init_ran", False):
        size = _validate_eevee_resolution(scene)
        if size is None:
            return
        _prepare_eevee_output_image(scene, size)
        _eevee_state["capture"] = _setup_eevee_compositor_capture(scene)
    _eevee_state["frame_count"] = _eevee_state.get("frame_count", 0) + 1
    _eevee_state["cancelled"] = False
    _eevee_state["last_result"] = None


@_persistent
def _eevee_render_post(scene, depsgraph=None):
    capture = _eevee_state.get("capture")
    if capture is None:
        return

    if not _is_eevee_render_pass_active(scene):
        return

    temp_dir = capture.get("temp_dir")
    frame = int(scene.frame_current)
    combined_path = _find_captured_exr(temp_dir, "dt_combined", frame=frame)
    depth_path = _find_captured_exr(temp_dir, "dt_depth", frame=frame)
    vector_path = _find_captured_exr(temp_dir, "dt_vector", frame=frame)
    try:
        scale = scene.render.resolution_percentage / 100.0
        size_x = int(scene.render.resolution_x * scale)
        size_y = int(scene.render.resolution_y * scale)
        size = (size_x, size_y)

        combined_cache = None
        depth_cache = None
        raw_depth_cache = None

        def _get_raw_depth():
            nonlocal raw_depth_cache
            if raw_depth_cache is None:
                if depth_path is None:
                    raise RuntimeError("Depth pass was not captured by EEVEE. Enable the Z pass in View Layer Passes.")
                raw_depth_cache = _load_exr_pass(depth_path)
            return raw_depth_cache

        def get_combined():
            nonlocal combined_cache
            if combined_cache is None:
                if combined_path is None:
                    raise RuntimeError("Combined pass was not captured by EEVEE.")
                linear_rgba = _load_exr_pass(combined_path)
                combined_cache = image_utils.scene_color_transform(
                    linear_rgba,
                    scene=scene,
                    color_space="sRGB",
                )
            return combined_cache

        def get_depth():
            nonlocal depth_cache
            if depth_cache is None:
                depth_cache = _normalize_depth_pass(_get_raw_depth())
            return depth_cache

        def has_combined():
            return combined_path is not None

        def has_depth():
            return depth_path is not None

        def get_vector_and_raw_depth():
            if vector_path is None:
                return None, None
            vec_pass = _load_exr_pass(vector_path)
            raw_d = _get_raw_depth() if depth_path is not None else None
            return vec_pass, raw_d

        try:
            dream_pixels = _run_dream_textures_generation(
                scene,
                size,
                get_combined,
                get_depth,
                has_combined,
                has_depth,
                get_vector_and_raw_depth,
                session_id="eevee_render_pass",
                test_break=lambda: _eevee_state.get("cancelled", False),
            )

            out_img = image_utils.np_to_bpy(
                dream_pixels,
                name=EEVEE_OUTPUT_IMAGE_NAME,
                existing_image=bpy.data.images.get(EEVEE_OUTPUT_IMAGE_NAME),
                color_space="sRGB",
                top_to_bottom=True,
            )
            comp_node = ensure_eevee_compositor_node(scene, image=out_img, create_tree_if_missing=False)
            _eevee_state["needs_recomposite"] = _compositor_node_is_linked(comp_node)
            _eevee_state["last_result"] = {
                "frame": frame,
                "pixels": dream_pixels,
            }
        except Exception:
            traceback.print_exc()
            raise
    finally:
        for path in (combined_path, depth_path, vector_path):
            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass


@_persistent
def _eevee_render_write(scene, depsgraph=None):
    if not _is_eevee_render_pass_active(scene):
        return
    if not getattr(scene, "dream_textures_eevee_overwrite_output", True):
        return
    last_result = _eevee_state.get("last_result")
    frame = int(scene.frame_current)
    if last_result is None or last_result.get("frame") != frame:
        return
    if scene.render.image_settings.file_format in _NON_STILL_FORMATS:
        video_buffer = _eevee_state.get("video_buffer")
        if video_buffer is None:
            video_buffer = {
                "dir": tempfile.mkdtemp(prefix="dt_eevee_video_"),
                "frames": [],
            }
            _eevee_state["video_buffer"] = video_buffer
        fname = f"frame_{'m' if frame < 0 else 'p'}{abs(frame):06d}.png"
        _save_eevee_frame_png(last_result["pixels"], os.path.join(video_buffer["dir"], fname))
        video_buffer["frames"].append((frame, fname))
        return
    _save_eevee_output_to_disk(last_result["pixels"], scene)


@_persistent
def _eevee_render_cancel(scene, depsgraph=None):
    _eevee_state["cancelled"] = True
    _eevee_state["needs_recomposite"] = False
    _eevee_state["frame_count"] = 0
    _eevee_state["last_result"] = None
    _eevee_state["init_ran"] = False
    _cleanup_eevee_capture_state()
    _cleanup_eevee_video_buffer()
    _cleanup_eevee_scratch_images()


@_persistent
def _eevee_render_complete(scene, depsgraph=None):
    needs_recomposite = _eevee_state.get("needs_recomposite", False)
    frame_count = _eevee_state.get("frame_count", 0)
    video_buffer = _eevee_state.get("video_buffer")
    was_active = _is_eevee_render_pass_active(scene)
    _eevee_state["needs_recomposite"] = False
    _eevee_state["frame_count"] = 0
    _eevee_state["last_result"] = None
    _eevee_state["init_ran"] = False
    _eevee_state["video_buffer"] = None
    _cleanup_eevee_capture_state()
    _cleanup_eevee_scratch_images()
    if (
        video_buffer is not None
        and video_buffer.get("frames")
        and was_active
        and getattr(scene, "dream_textures_eevee_overwrite_output", True)
        and not _eevee_state.get("encoding_video", False)
    ):
        config = _snapshot_video_encode_config(scene)
        _schedule_or_run_eevee_video_encode(video_buffer, config)
        return
    if video_buffer is not None:
        _cleanup_eevee_video_buffer(video_buffer)
    if (
        needs_recomposite
        and frame_count == 1
        and getattr(scene, "dream_textures_eevee_recomposite", True)
        and was_active
    ):
        _schedule_eevee_recomposite(scene)


_EEVEE_HANDLERS = (
    ("render_init", _eevee_render_init),
    ("render_pre", _eevee_render_pre),
    ("render_post", _eevee_render_post),
    ("render_write", _eevee_render_write),
    ("render_cancel", _eevee_render_cancel),
    ("render_complete", _eevee_render_complete),
)


class ExposeEeveeInCompositor(bpy.types.Operator):
    """Add a 'Dream Textures' Image node in the Compositor linked to EEVEE's Dream Textures output."""

    bl_idname = "dream_textures.expose_eevee_in_compositor"
    bl_label = "Add Dream Textures to Compositor"
    bl_description = "Add a 'Dream Textures' Image node in the Compositor linked to EEVEE's Dream Textures output"

    def execute(self, context):
        try:
            ensure_eevee_compositor_node(context.scene, create_tree_if_missing=True)
            self.report({'INFO'}, f"Added '{EEVEE_COMPOSITOR_NODE_NAME}' node to Compositor")
            return {'FINISHED'}
        except Exception as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}


def register_render_pass():
    if cycles is not None:
        def update_render_passes_decorator(original):
            def update_render_passes(self, scene=None, renderlayer=None):
                result = original(self, scene, renderlayer)
                self.register_pass(scene, renderlayer, "Dream Textures", 4, "RGBA", 'COLOR')
                return result
            return update_render_passes

        cycles.CyclesRender.update_render_passes = update_render_passes_decorator(cycles.CyclesRender.update_render_passes)

        def render_decorator(original):
            def render(self, depsgraph):
                scene = depsgraph.scene if hasattr(depsgraph, "scene") else depsgraph
                if not scene.dream_textures_render_properties_enabled:
                    return original(self, depsgraph)
                result = original(self, depsgraph)
                try:
                    original_result = self.get_result()
                    self.add_pass("Dream Textures", 4, "RGBA")
                    scale = scene.render.resolution_percentage / 100.0
                    size_x = int(scene.render.resolution_x * scale)
                    size_y = int(scene.render.resolution_y * scale)
                    if size_x % 64 != 0 or size_y % 64 != 0:
                        self.report({"ERROR"}, f"Image dimensions must be multiples of 64 (e.x. 512x512, 512x768, ...) closest is {round(size_x/64)*64}x{round(size_y/64)*64}")
                        return result
                    render_result = self.begin_result(0, 0, size_x, size_y)
                    for layer in render_result.layers:
                        for render_pass in layer.passes:
                            if render_pass.name == "Dream Textures":
                                try:
                                    self._render_dream_textures_pass(layer, (size_x, size_y), scene, render_pass, render_result)
                                except Exception as e:
                                    self.error_set(str(e))
                            else:
                                source_pass = None
                                for original_layer in original_result.layers:
                                    if layer.name == original_layer.name:
                                        for original_pass in original_layer.passes:
                                            if original_pass.name == render_pass.name:
                                                source_pass = original_pass
                                pixels = image_utils.render_pass_to_np(source_pass, size=(size_x, size_y))
                                image_utils.np_to_render_pass(pixels, render_pass)
                    self.end_result(render_result)
                except Exception as e:
                    print(e)
                return result
            return render

        cycles.CyclesRender.render = render_decorator(cycles.CyclesRender.render)
        cycles.CyclesRender._render_dream_textures_pass = _render_dream_textures_pass

    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is not None:
        for attr, fn in _EEVEE_HANDLERS:
            handler_list = getattr(handlers, attr, None)
            if handler_list is not None and fn not in handler_list:
                handler_list.append(fn)


def unregister_render_pass():
    if cycles is not None:
        global update_render_passes_original
        cycles.CyclesRender.update_render_passes = update_render_passes_original
        global render_original
        cycles.CyclesRender.render = render_original
        if hasattr(cycles.CyclesRender, "_render_dream_textures_pass"):
            del cycles.CyclesRender._render_dream_textures_pass

    _cleanup_eevee_capture_state()
    _cleanup_eevee_video_buffer()
    _cleanup_eevee_scratch_images()
    _eevee_state["last_result"] = None
    _eevee_state["init_ran"] = False

    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is not None:
        for attr, fn in _EEVEE_HANDLERS:
            handler_list = getattr(handlers, attr, None)
            if handler_list is not None:
                while fn in handler_list:
                    handler_list.remove(fn)


def _render_dream_textures_pass(self, layer, size, scene, render_pass, render_result):
    combined_cache = None
    depth_cache = None
    pass_names = {p.name for p in layer.passes}

    def combined():
        nonlocal combined_cache
        if combined_cache is None:
            self.update_stats("Dream Textures", "Applying color management transforms")
            combined_cache = image_utils.render_pass_to_np(layer.passes["Combined"], size, color_management=True, color_space="sRGB")
        return combined_cache

    def depth():
        nonlocal depth_cache
        if depth_cache is None:
            d = image_utils.render_pass_to_np(layer.passes["Depth"], size)
            depth_cache = _normalize_depth_pass(d)
        return depth_cache

    def has_combined():
        return "Combined" in pass_names

    def has_depth():
        return "Depth" in pass_names

    def get_vector_and_raw_depth():
        if "Vector" not in pass_names:
            return None, None
        vec = image_utils.render_pass_to_np(layer.passes["Vector"], size, top_to_bottom=True)
        raw_d = image_utils.render_pass_to_np(layer.passes["Depth"], size, top_to_bottom=True) if "Depth" in pass_names else None
        return vec, raw_d

    def step_callback(progress: List[api.GenerationResult]) -> bool:
        self.update_progress(progress[-1].progress / progress[-1].total)
        image_utils.np_to_render_pass(progress[-1].image, render_pass)
        self.update_result(render_result)  # This does not seem to have an effect.
        return True

    dream_pixels = _run_dream_textures_generation(
        scene,
        size,
        combined,
        depth,
        has_combined,
        has_depth,
        get_vector_and_raw_depth,
        session_id="render_pass",
        step_callback=step_callback,
        test_break=self.test_break,
        update_stats=self.update_stats,
    )

    # Perform an inverse transform so when Blender applies its transform everything looks correct.
    self.update_stats("Dream Textures", "Applying inverse color management transforms")
    image_utils.np_to_render_pass(dream_pixels, render_pass, inverse_color_management=True, color_space="sRGB")

    self.update_stats("Dream Textures", "Finished")
