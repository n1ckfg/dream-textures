import bpy
try:
    import cycles
except ImportError:
    cycles = None
import numpy as np
import os
from typing import List
import threading
from .generator_process import Generator
from . import api
from . import image_utils

pass_inputs = [
    ('color', 'Color', 'Provide the scene color as input'),
    ('depth', 'Depth', 'Provide the Z pass as depth input'),
    ('color_depth', 'Color and Depth', 'Provide the scene color and depth as input'),
]

update_render_passes_original = cycles.CyclesRender.update_render_passes if cycles is not None else None
render_original = cycles.CyclesRender.render if cycles is not None else None
# del_original = cycles.CyclesRender.__del__

def register_render_pass():
    if cycles is None:
        return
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

    # def del_decorator(original):
    #     def del_patch(self):
    #         result = original(self)
    #         kill_generator()
    #         return result
    #     return del_patch
    # cycles.CyclesRender.__del__ = del_decorator(cycles.CyclesRender.__del__)

def unregister_render_pass():
    if cycles is None:
        return
    global update_render_passes_original
    cycles.CyclesRender.update_render_passes = update_render_passes_original
    global render_original
    cycles.CyclesRender.render = render_original
    if hasattr(cycles.CyclesRender, "_render_dream_textures_pass"):
        del cycles.CyclesRender._render_dream_textures_pass
    # global del_original
    # cycles.CyclesRender.__del__ = del_original

def _render_dream_textures_pass(self, layer, size, scene, render_pass, render_result):
    combined_cache = None
    depth_cache = None

    def combined():
        nonlocal combined_cache
        if combined_cache is None:
            self.update_stats("Dream Textures", "Applying color management transforms")
            combined_cache = image_utils.render_pass_to_np(layer.passes["Combined"], size, color_management=True, color_space="sRGB")
        return combined_cache

    def depth():
        nonlocal depth_cache
        if depth_cache is None:
            d = image_utils.render_pass_to_np(layer.passes["Depth"], size).squeeze(2)
            depth_cache = (1 - np.interp(d, [0, np.ma.masked_equal(d, d.max(), copy=False).max()], [0, 1]))
        return depth_cache

    self.update_stats("Dream Textures", "Starting")
    
    prompt = scene.dream_textures_render_properties_prompt
    match scene.dream_textures_render_properties_pass_inputs:
        case 'color':
            task = api.ImageToImage(
                combined(),
                prompt.strength,
                True
            )
        case 'depth':
            task = api.DepthToImage(
                depth(),
                None,
                prompt.strength
            )
        case 'color_depth':
            task = api.DepthToImage(
                depth(),
                combined(),
                prompt.strength
            )
    event = threading.Event()
    dream_pixels = None
    generation_error = None
    def step_callback(progress: List[api.GenerationResult]) -> bool:
        if self.test_break():
            return False
        self.update_progress(progress[-1].progress / progress[-1].total)
        image_utils.np_to_render_pass(progress[-1].image, render_pass)
        self.update_result(render_result) # This does not seem to have an effect.
        return True
    def callback(results: List[api.GenerationResult] | Exception):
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
            pass_names = {p.name for p in layer.passes}
            if "Combined" in pass_names:
                flow_source = combined()[..., :3]
            elif "Depth" in pass_names:
                flow_source = np.repeat(depth()[..., None], 3, axis=-1).astype(np.float32)

        motion_vectors = None
        if ms in ("auto", "motion_vectors", "hybrid"):
            pass_names = {p.name for p in layer.passes}
            if "Vector" in pass_names:
                vec = image_utils.render_pass_to_np(layer.passes["Vector"], size, top_to_bottom=True)
                dx = vec[..., 0]
                dy = -vec[..., 1]
                if "Depth" in pass_names:
                    raw_d = image_utils.render_pass_to_np(layer.passes["Depth"], size, top_to_bottom=True).squeeze(2)
                    mesh_mask = (raw_d < raw_d.max() * 0.999).astype(np.float32)
                else:
                    mesh_mask = np.ones((size[1], size[0]), dtype=np.float32)
                motion_vectors = np.stack([dx, dy, mesh_mask], axis=-1).astype(np.float32)

        generated_args.temporal = temporal_props.to_config(
            scene,
            session_id="render_pass",
            flow_source=flow_source,
            motion_vectors=motion_vectors,
        )
    self.update_stats("Dream Textures", "Generating...")
    future = backend.generate(
        generated_args,
        step_callback=step_callback,
        callback=callback
    )

    if threading.current_thread() == threading.main_thread() and future is not None:
        while not future._done_event.wait(timeout=0.2):
            if self.test_break():
                future.cancel()
                raise InterruptedError("Render cancelled")
        results = future.result(last_only=True)
        dream_pixels = results[-1].image
    else:
        while not event.wait(timeout=0.2):
            if self.test_break():
                if future is not None:
                    future.cancel()
                raise InterruptedError("Render cancelled")
        if generation_error is not None:
            raise generation_error

    # Perform an inverse transform so when Blender applies its transform everything looks correct.
    self.update_stats("Dream Textures", "Applying inverse color management transforms")
    image_utils.np_to_render_pass(dream_pixels, render_pass, inverse_color_management=True, color_space="sRGB")

    self.update_stats("Dream Textures", "Finished")