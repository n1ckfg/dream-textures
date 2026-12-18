import threading

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np

_prev_motion_state = None
_motion_shader = None


def reset_motion_cache():
    """Clear cached previous-frame geometry and camera matrices for 3D motion vector rendering."""
    global _prev_motion_state
    _prev_motion_state = None


def _get_motion_shader():
    global _motion_shader
    if _motion_shader is not None:
        return _motion_shader

    vert_out = gpu.types.GPUStageInterfaceInfo("motion_interface")
    vert_out.smooth('VEC4', "v_cur_clip")
    vert_out.smooth('VEC4', "v_prev_clip")

    shader_info = gpu.types.GPUShaderCreateInfo()
    shader_info.push_constant('MAT4', "CurrentVP")
    shader_info.push_constant('MAT4', "PrevVP")
    shader_info.vertex_in(0, 'VEC3', "pos_cur")
    shader_info.vertex_in(1, 'VEC3', "pos_prev")
    shader_info.vertex_out(vert_out)
    shader_info.fragment_out(0, 'VEC4', "fragColor")

    shader_info.vertex_source("""
void main()
{
    vec4 cur_clip = CurrentVP * vec4(pos_cur, 1.0f);
    vec4 prev_clip = PrevVP * vec4(pos_prev, 1.0f);
    v_cur_clip = cur_clip;
    v_prev_clip = prev_clip;
    gl_Position = cur_clip;
}
""")

    shader_info.fragment_source("""
void main()
{
    vec3 cur_ndc = v_cur_clip.xyz / max(abs(v_cur_clip.w), 1e-6f);
    vec3 prev_ndc = v_prev_clip.xyz / max(abs(v_prev_clip.w), 1e-6f);
    float prev_z = prev_ndc.z * 0.5f + 0.5f;
    fragColor = vec4(prev_ndc.x - cur_ndc.x, prev_ndc.y - cur_ndc.y, prev_z, 1.0f);
}
""")

    _motion_shader = gpu.shader.create_from_info(shader_info)
    return _motion_shader


def _compute_visibility(dx: np.ndarray, dy: np.ndarray, prev_z: np.ndarray, mesh_mask: np.ndarray, prev_depth: np.ndarray | None) -> np.ndarray:
    h, w = dx.shape
    if prev_depth is None or prev_depth.shape != (h, w):
        return np.zeros((h, w), dtype=np.float32)

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xs + dx
    sy = ys + dy

    in_bounds = (
        (mesh_mask > 0.5)
        & (sx >= -0.5)
        & (sx <= w - 0.5)
        & (sy >= -0.5)
        & (sy <= h - 0.5)
    )
    ix = np.clip(np.rint(sx).astype(np.int32), 0, w - 1)
    iy = np.clip(np.rint(sy).astype(np.int32), 0, h - 1)
    sampled_prev_depth = prev_depth[iy, ix]

    # Soft depth-consistency check to suppress disocclusions at foreground/background boundaries.
    z_diff = np.abs(prev_z - sampled_prev_depth)
    vis = np.clip((0.02 - z_diff) / 0.015, 0.0, 1.0)
    vis = np.where(in_bounds, vis, 0.0).astype(np.float32)
    return vis


def render_motion_vectors(
    context,
    collection=None,
    width=None,
    height=None,
    matrix=None,
    projection_matrix=None,
    main_thread=False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render 3D backward screen-space motion vectors (H, W, 3) and visibility (H, W), top-to-bottom."""
    global _prev_motion_state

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
    current_vp = projection_matrix @ matrix
    frame = int(context.scene.frame_current)
    frame_start = int(context.scene.frame_start)
    frame_step = int(context.scene.frame_step) if context.scene.frame_step != 0 else 1

    def _execute():
        nonlocal result, error
        global _prev_motion_state
        try:
            prev_state = _prev_motion_state
            cache_valid = (
                prev_state is not None
                and frame != frame_start
                and frame == prev_state["frame"] + frame_step
                and prev_state["size"] == (height, width)
            )
            prev_vp = prev_state["vp"] if cache_valid else current_vp
            prev_verts_map = prev_state["verts"] if cache_valid else {}
            prev_matrix_map = prev_state["matrices"] if cache_valid else {}
            prev_depth = prev_state["depth"] if cache_valid else None

            cur_verts_map = {}
            cur_matrix_map = {}

            offscreen = gpu.types.GPUOffScreen(width, height)
            try:
                with offscreen.bind():
                    fb = gpu.state.active_framebuffer_get()
                    fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
                    gpu.state.depth_test_set('LESS_EQUAL')
                    gpu.state.depth_mask_set(True)

                    shader = _get_motion_shader()
                    shader.bind()
                    shader.uniform_float("CurrentVP", current_vp)
                    shader.uniform_float("PrevVP", prev_vp)

                    def render_object(obj, world_matrix, obj_key, depsgraph_arg=None):
                        mesh = None
                        try:
                            mesh = obj.to_mesh() if depsgraph_arg is None else obj.to_mesh(depsgraph=depsgraph_arg)
                            if mesh is None or len(mesh.vertices) == 0:
                                return
                            mesh.calc_loop_triangles()
                            if len(mesh.loop_triangles) == 0:
                                return

                            local_verts = np.empty((len(mesh.vertices), 3), dtype=np.float32)
                            indices = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
                            mesh.vertices.foreach_get("co", local_verts.ravel())
                            mesh.loop_triangles.foreach_get("vertices", indices.ravel())

                            mat_np = np.array(world_matrix, dtype=np.float32)
                            cur_verts = local_verts @ mat_np[:3, :3].T + mat_np[:3, 3]

                            if cache_valid and obj_key in prev_verts_map and prev_verts_map[obj_key].shape == cur_verts.shape:
                                prev_verts = prev_verts_map[obj_key]
                            elif cache_valid and obj_key in prev_matrix_map:
                                pmat = prev_matrix_map[obj_key]
                                prev_verts = local_verts @ pmat[:3, :3].T + pmat[:3, 3]
                            else:
                                prev_verts = cur_verts

                            cur_verts_map[obj_key] = cur_verts
                            cur_matrix_map[obj_key] = mat_np

                            batch = batch_for_shader(
                                shader,
                                'TRIS',
                                {"pos_cur": cur_verts, "pos_prev": prev_verts},
                                indices=indices,
                            )
                            batch.draw(shader)
                        except Exception:
                            return
                        finally:
                            if mesh is not None:
                                try:
                                    obj.to_mesh_clear()
                                except Exception:
                                    pass

                    if collection is None:
                        for inst_idx, inst in enumerate(context.object_instances):
                            obj = inst.object
                            if getattr(obj, "type", None) == 'GREASEPENCIL':
                                continue
                            pid = tuple(inst.persistent_id) if hasattr(inst, "persistent_id") else (inst_idx,)
                            obj_key = (obj.original.name_full, pid)
                            render_object(obj, inst.matrix_world, obj_key)
                    else:
                        for obj in collection.objects:
                            if getattr(obj, "type", None) == 'GREASEPENCIL':
                                continue
                            obj_key = (obj.original.name_full, (0,))
                            render_object(obj, obj.matrix_world, obj_key, depsgraph_arg=context)

                    rgba = np.array(fb.read_color(0, 0, width, height, 4, 0, 'FLOAT').to_list(), dtype=np.float32)
                    cur_depth = np.array(fb.read_depth(0, 0, width, height).to_list(), dtype=np.float32)
            finally:
                gpu.state.depth_test_set('NONE')
                offscreen.free()

            rgba = np.flipud(rgba)
            cur_depth = np.flipud(cur_depth)

            dx = rgba[..., 0] * (width * 0.5)
            dy = -rgba[..., 1] * (height * 0.5)
            prev_z = rgba[..., 2]
            mesh_mask = rgba[..., 3]

            # Zero flow where no mesh was rendered.
            dx = np.where(mesh_mask > 0.5, dx, 0.0).astype(np.float32)
            dy = np.where(mesh_mask > 0.5, dy, 0.0).astype(np.float32)

            visibility = _compute_visibility(dx, dy, prev_z, mesh_mask, prev_depth)
            motion_vectors = np.stack([dx, dy, mesh_mask], axis=-1).astype(np.float32)

            _prev_motion_state = {
                "frame": frame,
                "size": (height, width),
                "vp": current_vp.copy(),
                "verts": cur_verts_map,
                "matrices": cur_matrix_map,
                "depth": cur_depth,
            }
            result = (motion_vectors, visibility)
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
