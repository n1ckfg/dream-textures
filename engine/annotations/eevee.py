import os
import tempfile
import threading

import bpy
import gpu
import numpy as np

from . import viewport
from ... import image_utils


def get_eevee_engine_id() -> str:
    """Return the available internal EEVEE render engine identifier for this Blender version."""
    enum_items = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    available = {item.identifier for item in enum_items}
    for candidate in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        if candidate in available:
            return candidate
    raise RuntimeError(
        "No internal EEVEE render engine ('BLENDER_EEVEE' or 'BLENDER_EEVEE_NEXT') is available in this Blender build."
    )


def resolve_cache_dir(cache_dir: str = "") -> str:
    """Resolve the EEVEE pre-render cache directory, falling back to a temp directory when unset."""
    cleaned = (cache_dir or "").strip()
    if not cleaned or (cleaned.startswith("//") and not getattr(bpy.data, "filepath", "")):
        return os.path.join(tempfile.gettempdir(), "dream_textures_eevee_cache")
    return bpy.path.abspath(cleaned)


def eevee_cache_frame_path(cache_dir: str, frame: int) -> str:
    """Return the PNG file path for a pre-rendered EEVEE frame."""
    resolved_dir = resolve_cache_dir(cache_dir)
    frame_int = int(frame)
    frame_tag = f"-{abs(frame_int):04d}" if frame_int < 0 else f"{frame_int:04d}"
    return os.path.join(resolved_dir, f"frame_{frame_tag}.png")


def render_eevee_color(
    context,
    width=None,
    height=None,
    matrix=None,
    projection_matrix=None,
    use_scene_lights: bool = True,
    use_scene_world: bool = True,
    use_color_management: bool = True,
    main_thread: bool = False,
) -> np.ndarray:
    """Render EEVEE-shaded offscreen viewport color (bottom-to-top Linear RGBA float32)."""
    e = threading.Event()
    result = None
    error = None

    scale = getattr(context.scene.render, "resolution_percentage", 100) / 100.0
    width = width or max(1, int(context.scene.render.resolution_x * scale))
    height = height or max(1, int(context.scene.render.resolution_y * scale))
    if matrix is None or projection_matrix is None:
        if context.scene.camera is None:
            raise RuntimeError("Scene has no active camera")
    matrix = matrix or context.scene.camera.matrix_world.inverted()
    projection_matrix = projection_matrix or context.scene.camera.calc_matrix_camera(
        context,
        x=width,
        y=height,
    )

    def _execute():
        nonlocal result, error
        try:
            _, space, region = viewport.find_view3d()
            shading = space.shading
            overlay = space.overlay

            prev_shading_type = shading.type
            prev_use_scene_lights = shading.use_scene_lights
            prev_use_scene_world = shading.use_scene_world
            has_render_pass = hasattr(shading, "render_pass")
            prev_render_pass = shading.render_pass if has_render_pass else None
            prev_show_overlays = overlay.show_overlays
            prev_show_gizmo = space.show_gizmo

            try:
                shading.type = 'MATERIAL'
                shading.use_scene_lights = bool(use_scene_lights)
                shading.use_scene_world = bool(use_scene_world)
                if has_render_pass:
                    try:
                        shading.render_pass = 'COMBINED'
                    except (TypeError, ValueError):
                        pass
                overlay.show_overlays = False
                space.show_gizmo = False

                draw_background = not bool(getattr(context.scene.render, "film_transparent", False))
                offscreen = gpu.types.GPUOffScreen(width, height)
                try:
                    try:
                        offscreen.draw_view3d(
                            context.scene,
                            context.view_layer,
                            space,
                            region,
                            matrix,
                            projection_matrix,
                            draw_background=draw_background,
                            do_color_management=bool(use_color_management),
                        )
                    except TypeError:
                        offscreen.draw_view3d(
                            context.scene,
                            context.view_layer,
                            space,
                            region,
                            matrix,
                            projection_matrix,
                            do_color_management=bool(use_color_management),
                        )
                    with offscreen.bind():
                        fb = gpu.state.active_framebuffer_get()
                        color = np.array(
                            fb.read_color(0, 0, width, height, 4, 0, 'FLOAT').to_list(),
                            dtype=np.float32,
                        )
                finally:
                    offscreen.free()
            finally:
                for setter in (
                    lambda: setattr(shading, "type", prev_shading_type),
                    lambda: setattr(shading, "use_scene_lights", prev_use_scene_lights),
                    lambda: setattr(shading, "use_scene_world", prev_use_scene_world),
                    lambda: setattr(shading, "render_pass", prev_render_pass) if has_render_pass else None,
                    lambda: setattr(overlay, "show_overlays", prev_show_overlays),
                    lambda: setattr(space, "show_gizmo", prev_show_gizmo),
                ):
                    try:
                        setter()
                    except Exception:
                        pass

            if use_color_management:
                # Clip RGB prior to srgb_to_linear to prevent NaNs from out-of-range floats.
                color[..., :3] = np.clip(color[..., :3], 0.0, 1.0)
                color = image_utils.srgb_to_linear(color).astype(np.float32, copy=False)

            result = color
        except Exception as ex:
            error = ex
        finally:
            e.set()

    if main_thread or threading.current_thread() == threading.main_thread():
        _execute()
        if error is not None:
            raise error
        return result
    else:
        bpy.app.timers.register(_execute, first_interval=0)
        e.wait()
        if error is not None:
            raise error
        return result


def load_prerendered_eevee_frame(context, cache_dir: str = "", width=None, height=None) -> np.ndarray:
    """Load a pre-rendered EEVEE PNG frame from cache in bottom-to-top Linear RGBA float32 format."""
    scale = getattr(context.scene.render, "resolution_percentage", 100) / 100.0
    width = width or max(1, int(context.scene.render.resolution_x * scale))
    height = height or max(1, int(context.scene.render.resolution_y * scale))
    frame_path = eevee_cache_frame_path(cache_dir, context.scene.frame_current)
    if not os.path.isfile(frame_path):
        raise FileNotFoundError(
            f"Pre-rendered EEVEE frame not found at '{frame_path}'. Click 'Render Frame' or 'Render Animation' on the EEVEE Render node first, or switch to Live mode."
        )
    image = image_utils.image_to_np(
        frame_path,
        default_color_space="sRGB",
        to_color_space="Linear",
        top_to_bottom=False,
    )
    if image_utils.size(image) != (width, height):
        image = image_utils.resize(image, (width, height))
    return image


def prerender_eevee(scene, cache_dir: str = "", animation: bool = False) -> str:
    """Temporarily switch to EEVEE, render frame(s) to PNG RGBA in the cache directory, and restore render settings."""
    resolved_dir = resolve_cache_dir(cache_dir)
    os.makedirs(resolved_dir, exist_ok=True)
    eevee_engine = get_eevee_engine_id()

    render = scene.render
    image_settings = render.image_settings

    prev_engine = render.engine
    prev_filepath = render.filepath
    prev_use_file_extension = render.use_file_extension
    prev_use_overwrite = render.use_overwrite
    prev_use_placeholder = render.use_placeholder
    prev_media_type = getattr(image_settings, "media_type", None)
    prev_file_format = image_settings.file_format
    prev_color_mode = image_settings.color_mode
    prev_color_depth = image_settings.color_depth

    from ... import render_pass

    try:
        render.engine = eevee_engine
        render.use_file_extension = True
        render.use_overwrite = True
        render.use_placeholder = False
        if hasattr(image_settings, "media_type"):
            image_settings.media_type = 'IMAGE'
        image_settings.file_format = 'PNG'
        image_settings.color_mode = 'RGBA'
        image_settings.color_depth = '8'

        with render_pass.suspend_eevee_render_pass():
            if animation:
                render.filepath = os.path.join(resolved_dir, "frame_####")
                bpy.ops.render.render(animation=True)
            else:
                frame_path = eevee_cache_frame_path(resolved_dir, scene.frame_current)
                render.filepath = os.path.splitext(frame_path)[0]
                bpy.ops.render.render(write_still=True)
    finally:
        for setter in (
            lambda: setattr(render, "engine", prev_engine),
            lambda: setattr(render, "filepath", prev_filepath),
            lambda: setattr(render, "use_file_extension", prev_use_file_extension),
            lambda: setattr(render, "use_overwrite", prev_use_overwrite),
            lambda: setattr(render, "use_placeholder", prev_use_placeholder),
            lambda: setattr(image_settings, "media_type", prev_media_type) if prev_media_type is not None else None,
            lambda: setattr(image_settings, "file_format", prev_file_format),
            lambda: setattr(image_settings, "color_mode", prev_color_mode),
            lambda: setattr(image_settings, "color_depth", prev_color_depth),
        ):
            try:
                setter()
            except Exception:
                pass

    return resolved_dir
