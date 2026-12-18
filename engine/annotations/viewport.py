import bpy
import gpu
import numpy as np
import threading

def find_view3d():
    """Find a `(area, space, region)` tuple for an open 3D Viewport."""
    screens = []
    screen = getattr(bpy.context, "screen", None)
    if screen is not None:
        screens.append(screen)
    wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        for window in wm.windows:
            if window.screen is not None and window.screen not in screens:
                screens.append(window.screen)
    data = getattr(bpy, "data", None)
    if data is not None and hasattr(data, "screens"):
        for data_screen in data.screens:
            if data_screen not in screens:
                screens.append(data_screen)

    for candidate in screens:
        for area in candidate.areas:
            if area.type != 'VIEW_3D':
                continue
            space = next((s for s in area.spaces if s.type == 'VIEW_3D'), None)
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if space is not None and region is not None:
                return area, space, region

    raise RuntimeError(
        "No 3D Viewport area found. Keep at least one 3D Viewport in the blend file, or use Pre-rendered Cache mode."
    )


def render_viewport_color(context, width=None, height=None, matrix=None, projection_matrix=None, main_thread=False):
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
        y=height
    )

    def _execute():
        nonlocal result, error
        try:
            _, space, region = find_view3d()
            offscreen = gpu.types.GPUOffScreen(width, height)
            try:
                with offscreen.bind():
                    fb = gpu.state.active_framebuffer_get()
                    fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1)
                    gpu.state.depth_test_set('LESS_EQUAL')
                    gpu.state.depth_mask_set(True)
                    with gpu.matrix.push_pop():
                        gpu.matrix.load_matrix(matrix)
                        gpu.matrix.load_projection_matrix(projection_matrix)
                        offscreen.draw_view3d(
                            context.scene,
                            context.view_layer,
                            space,
                            region,
                            matrix,
                            projection_matrix,
                            do_color_management=False
                        )
                    color = np.array(fb.read_color(0, 0, width, height, 4, 0, 'FLOAT').to_list())
            finally:
                gpu.state.depth_test_set('NONE')
                offscreen.free()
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