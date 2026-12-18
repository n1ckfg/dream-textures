import bpy
from .dream_texture import create_panel, prompt_panel, advanced_panel
from ...property_groups.dream_prompt import backend_options
from ...generator_process.models import ModelType
from ...preferences import model_lookup, ensure_models_loaded
from ...property_groups.temporal import draw_temporal_settings
from ...render_pass import (
    EEVEE_ENGINES,
    SUPPORTED_RENDER_PASS_ENGINES,
    EEVEE_OUTPUT_IMAGE_NAME,
    EEVEE_COMPOSITOR_NODE_NAME,
)

class RenderPropertiesPanel(bpy.types.Panel):
    """Panel for Dream Textures render properties"""
    bl_label = "Dream Textures"
    bl_idname = "DREAM_PT_dream_render_properties_panel"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(self, context):
        return context.scene.render.engine in SUPPORTED_RENDER_PASS_ENGINES

    def draw_header(self, context):
        self.layout.prop(context.scene, "dream_textures_render_properties_enabled", text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.active = context.scene.dream_textures_render_properties_enabled

        if len(backend_options(self, context)) > 1:
            layout.prop(context.scene.dream_textures_render_properties_prompt, "backend")
        layout.prop(context.scene.dream_textures_render_properties_prompt, 'model')
        layout.prop(context.scene.dream_textures_render_properties_prompt, "strength")
        layout.prop(context.scene, "dream_textures_render_properties_pass_inputs")
        if context.scene.render.engine in EEVEE_ENGINES:
            layout.prop(context.scene, "dream_textures_eevee_recomposite")
            layout.prop(context.scene, "dream_textures_eevee_overwrite_output")
            layout.operator("dream_textures.expose_eevee_in_compositor", icon='NODETREE')
            box = layout.box()
            box.use_property_split = False
            box.label(text=f"EEVEE exposes output via the '{EEVEE_COMPOSITOR_NODE_NAME}' Compositor node", icon="INFO")
            box.label(text=f"('{EEVEE_OUTPUT_IMAGE_NAME}' image; Render Layers pins are Cycles-only)")
        if context.scene.dream_textures_render_properties_pass_inputs != 'color':
            if not bpy.context.view_layer.use_pass_z:
                box = layout.box()
                box.label(text="Z Pass Disabled", icon="ERROR")
                box.label(text="Enable the Z pass to use depth pass inputs")
                box.use_property_split = False
                box.prop(context.view_layer, "use_pass_z")
            
            ensure_models_loaded(context)
            selected_model = model_lookup.get(context.scene.dream_textures_render_properties_prompt.model)
            if selected_model is not None and selected_model.model_type not in (ModelType.DEPTH, ModelType.UNSPECIFIED_CHECKPOINT):
                box = layout.box()
                box.label(text="Unsupported model", icon="ERROR")
                box.label(text="Select a depth-compatible checkpoint from your ComfyUI models folder")

def render_properties_panels():
    yield RenderPropertiesPanel
    def get_prompt(context):
        return context.scene.dream_textures_render_properties_prompt
    space_type = RenderPropertiesPanel.bl_space_type
    region_type = RenderPropertiesPanel.bl_region_type
    panels = [
        *create_panel(space_type, region_type, RenderPropertiesPanel.bl_idname, prompt_panel, get_prompt, True),
        *create_panel(space_type, region_type, RenderPropertiesPanel.bl_idname, advanced_panel, get_prompt, True),
    ]
    for panel in panels:
        def draw_decorator(original):
            def draw(self, context):
                self.layout.enabled = context.scene.dream_textures_render_properties_enabled
                return original(self, context)
            return draw
        panel.draw = draw_decorator(panel.draw)
        if hasattr(panel, 'draw_header_preset'):
            panel.draw_header_preset = draw_decorator(panel.draw_header_preset)
        if hasattr(panel, 'draw_header'):
            panel.draw_header = draw_decorator(panel.draw_header)
        yield panel

    class TemporalStabilityPanel(bpy.types.Panel):
        bl_label = "Temporal Stability"
        bl_idname = "DREAM_PT_dream_render_properties_temporal"
        bl_parent_id = RenderPropertiesPanel.bl_idname
        bl_space_type = space_type
        bl_region_type = region_type
        bl_context = 'render'
        bl_options = {'DEFAULT_CLOSED'}

        def draw_header(self, context):
            self.layout.enabled = context.scene.dream_textures_render_properties_enabled
            self.layout.prop(context.scene.dream_textures_temporal, "enabled", text="")

        def draw(self, context):
            self.layout.enabled = context.scene.dream_textures_render_properties_enabled
            draw_temporal_settings(self.layout, context, is_cycles=True)

    yield TemporalStabilityPanel