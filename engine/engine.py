import bpy
import gpu
from bl_ui.properties_render import RenderButtonsPanel
from bl_ui.properties_output import RenderOutputButtonsPanel
from bl_ui.properties_view_layer import ViewLayerButtonsPanel
import numpy as np
from ..ui.panels.dream_texture import optimization_panels
from .node_tree import DreamTexturesNodeTree
from ..engine import node_executor
from .annotations import depth
from ..property_groups.dream_prompt import backend_options
from .nodes.pipeline_nodes import NodeStableDiffusion
from .nodes.input_nodes import NodeRenderProperties
from .nodes.annotation_nodes import NodeAnnotationEevee
from ..generator_process import actor
from ..property_groups.temporal import draw_temporal_settings
from .. import image_utils

class DreamTexturesRenderEngine(bpy.types.RenderEngine):
    """A custom Dream Textures render engine, that uses Stable Diffusion and scene data to render images, instead of as a pass on top of Cycles."""

    bl_idname = "DREAM_TEXTURES"
    bl_label = "Dream Textures"
    bl_use_preview = False
    bl_use_postprocess = True
    bl_use_gpu_context = actor.main_thread_rendering

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __del__(self):
        pass

    def render(self, depsgraph):
        scene = depsgraph.scene
        scale = getattr(scene.render, "resolution_percentage", 100) / 100.0
        size_x = max(1, int(scene.render.resolution_x * scale))
        size_y = max(1, int(scene.render.resolution_y * scale))
        result = self.begin_result(0, 0, size_x, size_y)
        layer = result.layers[0].passes["Combined"]
        self.update_result(result)

        try:
            try:
                progress = 0
                def node_begin(node):
                    self.update_stats("Node", node.label or node.name)
                def node_update(response):
                    if isinstance(response, np.ndarray):
                        try:
                            if image_utils.size(response) != (size_x, size_y):
                                response = image_utils.resize(response, (size_x, size_y))
                            image_utils.np_to_render_pass(response, layer, top_to_bottom=False)
                            self.update_result(result)
                        except:
                            pass
                def node_end(_):
                    nonlocal progress
                    progress += 1
                    self.update_progress(progress / len(scene.dream_textures_render_engine.node_tree.nodes))
                group_outputs = node_executor.execute(scene.dream_textures_render_engine.node_tree, depsgraph, node_begin=node_begin, node_update=node_update, node_end=node_end, test_break=self.test_break)
                node_result = group_outputs[0][1]
                for k, v in group_outputs:
                    if type(v) == int or type(v) == str or type(v) == float:
                        self.get_result().stamp_data_add_field(k, str(v))
            except Exception as error:
                self.report({'ERROR'}, str(error))
                raise error

            if image_utils.size(node_result) != (size_x, size_y):
                node_result = image_utils.resize(node_result, (size_x, size_y))
            image_utils.np_to_render_pass(node_result, layer, top_to_bottom=False)

            if "Depth" in result.layers[0].passes:
                z = depth.render_depth_map(depsgraph, invert=True, width=size_x, height=size_y)
                image_utils.np_to_render_pass(z, result.layers[0].passes["Depth"], top_to_bottom=False)
        finally:
            self.end_result(result)
    
    def update_render_passes(self, scene=None, renderlayer=None):
        self.register_pass(scene, renderlayer, "Combined", 4, "RGBA", 'COLOR')
        self.register_pass(scene, renderlayer, "Depth", 1, "Z", 'VALUE')

class NewEngineNodeTree(bpy.types.Operator):
    bl_idname = "dream_textures.new_engine_node_tree"
    bl_label = "New Node Tree"

    def execute(self, context):
        # TODO: Get the name of the default node tree from a config file
        # TODO: type is deprecated https://docs.blender.org/api/current/bpy.types.NodeTree.html 
        #       When testing the type of the resulting node tree using  bpy.data.node_groups['Dream Textures Node Tree'].type it is '' because of that
        bpy.ops.node.new_node_tree(type=DreamTexturesNodeTree.bl_idname, name="Dream Textures Node Editor")
        # Get the newly generated node tree
        node_tree = bpy.data.node_groups[-1]
        node_sd = node_tree.nodes.new(type=NodeStableDiffusion.bl_idname)
        node_sd.location = (200, 200)
        node_out = node_tree.nodes.new(type="NodeGroupOutput")
        # Blender 4.0 uses a new API for in- and outputs
        if bpy.app.version[0] > 3:
            node_tree.interface.new_socket('Image', description="Output of the final image.", in_out='OUTPUT', socket_type='NodeSocketColor')
        else:
            node_tree.outputs.new('NodeSocketColor','Image')
        node_out.location = (400, 200)
        node_tree.links.new(node_sd.outputs['Image'], node_out.inputs['Image'])
        node_props = node_tree.nodes.new(type=NodeRenderProperties.bl_idname)
        node_props.location = (0,200)
        node_tree.links.new(node_props.outputs['Resolution X'], node_sd.inputs['Width'])
        node_tree.links.new(node_props.outputs['Resolution Y'], node_sd.inputs['Height'])
        # in case the node editor is open, synchronize the open node trees:
        for area in context.screen.areas:
            if area.type == 'NODE_EDITOR':
                if area.spaces.active.tree_type == DreamTexturesNodeTree.bl_idname:
                    area.spaces.active.node_tree = node_tree
        return {'FINISHED'}

class NewEeveeEngineNodeTree(bpy.types.Operator):
    bl_idname = "dream_textures.new_eevee_engine_node_tree"
    bl_label = "New EEVEE Node Tree"
    bl_description = "Create a Dream Textures node tree wired with an EEVEE Render node for Image-to-Image rendering"

    def execute(self, context):
        bpy.ops.node.new_node_tree(type=DreamTexturesNodeTree.bl_idname, name="Dream Textures EEVEE")
        node_tree = bpy.data.node_groups[-1]

        node_props = node_tree.nodes.new(type=NodeRenderProperties.bl_idname)
        node_props.location = (-250, 200)

        node_eevee = node_tree.nodes.new(type=NodeAnnotationEevee.bl_idname)
        node_eevee.location = (-250, -50)

        node_sd = node_tree.nodes.new(type=NodeStableDiffusion.bl_idname)
        node_sd.location = (150, 150)
        node_sd.task = 'image_to_image'
        node_sd.inputs['Noise Strength'].default_value = 0.5
        node_sd.prompt.backend = context.scene.dream_textures_render_engine.backend

        node_out = node_tree.nodes.new(type="NodeGroupOutput")
        node_out.location = (500, 150)
        if bpy.app.version[0] > 3:
            node_tree.interface.new_socket('Image', description="Output of the final image.", in_out='OUTPUT', socket_type='NodeSocketColor')
        else:
            node_tree.outputs.new('NodeSocketColor', 'Image')

        node_tree.links.new(node_props.outputs['Resolution X'], node_sd.inputs['Width'])
        node_tree.links.new(node_props.outputs['Resolution Y'], node_sd.inputs['Height'])
        node_tree.links.new(node_eevee.outputs['Color'], node_sd.inputs['Source Image'])
        node_tree.links.new(node_sd.outputs['Image'], node_out.inputs['Image'])

        context.scene.dream_textures_render_engine.node_tree = node_tree

        for area in context.screen.areas:
            if area.type == 'NODE_EDITOR':
                if area.spaces.active.tree_type == DreamTexturesNodeTree.bl_idname:
                    area.spaces.active.node_tree = node_tree
        return {'FINISHED'}

def draw_device(self, context):
    scene = context.scene
    layout = self.layout
    layout.use_property_split = True
    layout.use_property_decorate = False

    if context.engine == DreamTexturesRenderEngine.bl_idname:
        layout.template_ID(scene.dream_textures_render_engine, "node_tree", text="Node Tree", new=NewEngineNodeTree.bl_idname)
        row = layout.row()
        row.operator(NewEeveeEngineNodeTree.bl_idname, icon='SHADING_RENDERED')
        layout.prop(scene.dream_textures_render_engine, "backend")

def _poll_node_tree(self, value):
    return value.bl_idname == "DreamTexturesNodeTree"

def _update_engine_backend(self, context):
    if self.node_tree is not None:
        for node in self.node_tree.nodes:
            if node.bl_idname == NodeStableDiffusion.bl_idname:
                node.prompt.backend = self.backend
    context.scene.dream_textures_engine_prompt.backend = self.backend

class DreamTexturesRenderEngineProperties(bpy.types.PropertyGroup):
    node_tree: bpy.props.PointerProperty(type=DreamTexturesNodeTree, name="Node Tree", poll=_poll_node_tree)
    backend: bpy.props.EnumProperty(name="Backend", items=backend_options, default=0, description="The backend to use for all pipeline nodes", update=_update_engine_backend)

def engine_panels():
    bpy.types.RENDER_PT_output.COMPAT_ENGINES.add(DreamTexturesRenderEngine.bl_idname)
    bpy.types.RENDER_PT_color_management.COMPAT_ENGINES.add(DreamTexturesRenderEngine.bl_idname)
    bpy.types.RENDER_PT_stamp.COMPAT_ENGINES.add(DreamTexturesRenderEngine.bl_idname)
    bpy.types.RENDER_PT_format.COMPAT_ENGINES.add(DreamTexturesRenderEngine.bl_idname)
    if hasattr(bpy.types, "RENDER_PT_film"):
        bpy.types.RENDER_PT_film.COMPAT_ENGINES.add(DreamTexturesRenderEngine.bl_idname)
    bpy.types.DATA_PT_lens.COMPAT_ENGINES.add(DreamTexturesRenderEngine.bl_idname)
    def get_prompt(context):
        return context.scene.dream_textures_engine_prompt
    class RenderPanel(bpy.types.Panel, RenderButtonsPanel):
        COMPAT_ENGINES = {DreamTexturesRenderEngine.bl_idname}

        def draw(self, context):
            self.layout.use_property_decorate = True
    class OutputPanel(bpy.types.Panel, RenderOutputButtonsPanel):
        COMPAT_ENGINES = {DreamTexturesRenderEngine.bl_idname}

        def draw(self, context):
            self.layout.use_property_decorate = True
    
    class ViewLayerPanel(bpy.types.Panel, ViewLayerButtonsPanel):
        COMPAT_ENGINES = {DreamTexturesRenderEngine.bl_idname}

        def draw(self, context):
            pass

    # Render Properties
    yield from optimization_panels(RenderPanel, 'engine', get_prompt, "")

    class TemporalStabilityEnginePanel(RenderPanel):
        """Temporal stability controls for the Dream Textures render engine."""
        bl_idname = "DREAM_PT_dream_panel_temporal_engine"
        bl_label = "Temporal Stability"
        bl_options = {'DEFAULT_CLOSED'}

        def draw_header(self, context):
            self.layout.prop(context.scene.dream_textures_temporal, "enabled", text="")

        def draw(self, context):
            super().draw(context)
            draw_temporal_settings(self.layout, context, is_cycles=False)

    yield TemporalStabilityEnginePanel

    class NodeTreeInputsPanel(RenderPanel):
        """Create a subpanel for format options"""
        bl_idname = f"DREAM_PT_dream_panel_node_tree_inputs_engine"
        bl_label = "Inputs"

        def draw(self, context):
            super().draw(context)
            layout = self.layout
            layout.use_property_split = True

            node_tree = context.scene.dream_textures_render_engine.node_tree
            if node_tree is not None:
                if hasattr(node_tree, "interface"):
                    for item in node_tree.interface.items_tree:
                        if item.item_type == 'SOCKET' and item.in_out == 'INPUT' and hasattr(item, "default_value"):
                            layout.prop(item, "default_value", text=item.name)
                elif hasattr(node_tree, "inputs"):
                    for input in node_tree.inputs:
                        layout.prop(input, "default_value", text=input.name)
    yield NodeTreeInputsPanel

    # View Layer
    class ViewLayerPassesPanel(ViewLayerPanel):
        bl_idname = "DREAM_PT_dream_panel_view_layer_passes"
        bl_label = "Passes"

        def draw(self, context):
            layout = self.layout
            layout.use_property_split = True
            layout.use_property_decorate = False

            view_layer = context.view_layer

            col = layout.column()
            col.prop(view_layer, "use_pass_combined")
            col.prop(view_layer, "use_pass_z")
            col.prop(view_layer, "use_pass_normal")
    yield ViewLayerPassesPanel

    # Bone properties
    class OpenPoseArmaturePanel(bpy.types.Panel):
        bl_idname = "DREAM_PT_dream_textures_armature_openpose"
        bl_label = "OpenPose"
        bl_space_type = 'PROPERTIES'
        bl_region_type = 'WINDOW'
        bl_context = "data"

        @classmethod
        def poll(cls, context):
            return context.armature
        
        def draw_header(self, context):
            bone = context.bone or context.edit_bone
            if bone:
                self.layout.prop(bone.dream_textures_openpose, "enabled", text="")

        def draw(self, context):
            layout = self.layout

            armature = context.armature

            p = armature.dream_textures_openpose

            row = layout.row()
            row.prop(p, "EAR_L", toggle=True)
            row.prop(p, "EYE_L", toggle=True)
            row.prop(p, "EYE_R", toggle=True)
            row.prop(p, "EAR_R", toggle=True)
            layout.prop(p, "NOSE", toggle=True)
            row = layout.row()
            row.prop(p, "SHOULDER_L", toggle=True)
            row.prop(p, "CHEST", toggle=True)
            row.prop(p, "SHOULDER_R", toggle=True)
            row = layout.row()
            row.prop(p, "ELBOW_L", toggle=True)
            row.separator()
            row.prop(p, "HIP_L", toggle=True)
            row.prop(p, "HIP_R", toggle=True)
            row.separator()
            row.prop(p, "ELBOW_R", toggle=True)
            row = layout.row()
            row.prop(p, "HAND_L", toggle=True)
            row.separator()
            row.prop(p, "KNEE_L", toggle=True)
            row.prop(p, "KNEE_R", toggle=True)
            row.separator()
            row.prop(p, "HAND_R", toggle=True)
            row = layout.row()
            row.prop(p, "FOOT_L", toggle=True)
            row.prop(p, "FOOT_R", toggle=True)

    yield OpenPoseArmaturePanel
    class OpenPoseBonePanel(bpy.types.Panel):
        bl_idname = "DREAM_PT_dream_textures_bone_openpose"
        bl_label = "OpenPose"
        bl_space_type = 'PROPERTIES'
        bl_region_type = 'WINDOW'
        bl_context = "bone"

        @classmethod
        def poll(cls, context):
            return context.bone and context.scene.render.engine == 'DREAM_TEXTURES'
        
        def draw_header(self, context):
            bone = context.bone
            if bone:
                self.layout.prop(bone.dream_textures_openpose, "enabled", text="")

        def draw(self, context):
            layout = self.layout
            layout.use_property_split = True

            bone = context.bone

            layout.enabled = bone.dream_textures_openpose.enabled
            layout.prop(bone.dream_textures_openpose, "bone")
            layout.prop(bone.dream_textures_openpose, "side")

    yield OpenPoseBonePanel

    class ADE20KObjectPanel(bpy.types.Panel):
        bl_idname = "DREAM_PT_dream_textures_object_ade20k"
        bl_label = "ADE20K Segmentation"
        bl_space_type = 'PROPERTIES'
        bl_region_type = 'WINDOW'
        bl_context = "object"

        @classmethod
        def poll(cls, context):
            return context.object and context.scene.render.engine == 'DREAM_TEXTURES'
        
        def draw_header(self, context):
            object = context.object
            if object:
                self.layout.prop(object.dream_textures_ade20k, "enabled", text="")

        def draw(self, context):
            layout = self.layout
            layout.use_property_split = True

            object = context.object

            layout.enabled = object.dream_textures_ade20k.enabled
            r = layout.split(factor=0.9)
            r.prop(object.dream_textures_ade20k, "annotation")
            c = r.column()
            c.enabled = False
            c.prop(object.dream_textures_ade20k, "color")

    yield ADE20KObjectPanel