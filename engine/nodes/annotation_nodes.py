import bpy
from ..node import DreamTexturesNode
from ..annotations import depth
from ..annotations import normal
from ..annotations import openpose
from ..annotations import ade20k
from ..annotations import viewport
from ..annotations import motion
from ..annotations import eevee
import numpy as np

annotation_src = (
    ('collection', 'Collection', 'Render the annotation for a specific collection'),
    ('scene', 'Scene', 'Render the annotation for the entire scene'),
)

def _update_annotation_inputs(self, context):
    inputs = {socket.name: socket for socket in self.inputs}
    inputs['Collection'].enabled = self.src == 'collection'

class NodeAnnotationDepth(DreamTexturesNode):
    bl_idname = "dream_textures.node_annotation_depth"
    bl_label = "Depth Map"

    src: bpy.props.EnumProperty(name="", items=annotation_src, update=_update_annotation_inputs)

    def init(self, context):
        self.inputs.new("NodeSocketCollection", "Collection")
        self.inputs.new("NodeSocketBool", "Invert")

        self.outputs.new("NodeSocketColor", "Depth Map")

    def draw_buttons(self, context, layout):
        layout.prop(self, "src")

    def execute(self, context, collection, invert):
        depth_map = depth.render_depth_map(context.depsgraph, collection=collection if self.src == 'collection' else None, invert=invert)
        context.update(depth_map)
        return {
            'Depth Map': depth_map,
        }

class NodeAnnotationNormal(DreamTexturesNode):
    bl_idname = "dream_textures.node_annotation_normal"
    bl_label = "Normal Map"

    src: bpy.props.EnumProperty(name="", items=annotation_src, update=_update_annotation_inputs)

    def init(self, context):
        self.inputs.new("NodeSocketCollection", "Collection")

        self.outputs.new("NodeSocketColor", "Normal Map")

    def draw_buttons(self, context, layout):
        layout.prop(self, "src")

    def execute(self, context, collection):
        normal_map = normal.render_normal_map(context.depsgraph, collection=collection if self.src == 'collection' else None)
        context.update(normal_map)
        return {
            'Normal Map': normal_map,
        }

class NodeAnnotationOpenPose(DreamTexturesNode):
    bl_idname = "dream_textures.node_annotation_openpose"
    bl_label = "OpenPose Map"

    src: bpy.props.EnumProperty(name="", items=annotation_src, update=_update_annotation_inputs)

    def init(self, context):
        self.inputs.new("NodeSocketCollection", "Collection")

        self.outputs.new("NodeSocketColor", "OpenPose Map")

    def draw_buttons(self, context, layout):
        layout.prop(self, "src")

    def execute(self, context, collection):
        openpose_map = openpose.render_openpose_map(context.depsgraph, collection=collection if self.src == 'collection' else None)
        context.update(openpose_map)
        return {
            'OpenPose Map': openpose_map
        }

class NodeAnnotationADE20K(DreamTexturesNode):
    bl_idname = "dream_textures.node_annotation_ade20k"
    bl_label = "ADE20K Segmentation Map"

    src: bpy.props.EnumProperty(name="", items=annotation_src, update=_update_annotation_inputs)

    def init(self, context):
        self.inputs.new("NodeSocketCollection", "Collection")

        self.outputs.new("NodeSocketColor", "Segmentation Map")

    def draw_buttons(self, context, layout):
        layout.prop(self, "src")

    def execute(self, context, collection):
        ade20k_map = ade20k.render_ade20k_map(context.depsgraph, collection=collection if self.src == 'collection' else None)
        context.update(ade20k_map)
        return {
            'Segmentation Map': ade20k_map
        }

class NodeAnnotationViewport(DreamTexturesNode):
    bl_idname = "dream_textures.node_annotation_viewport"
    bl_label = "Viewport Color"

    def init(self, context):
        self.outputs.new("NodeSocketColor", "Viewport Color")

    def draw_buttons(self, context, layout):
        pass

    def execute(self, context):
        color = viewport.render_viewport_color(context.depsgraph)
        context.update(color)
        return {
            'Viewport Color': color
        }


class NodeAnnotationMotion(DreamTexturesNode):
    bl_idname = "dream_textures.node_annotation_motion"
    bl_label = "Motion Vectors"

    src: bpy.props.EnumProperty(name="", items=annotation_src, update=_update_annotation_inputs)

    def init(self, context):
        self.inputs.new("NodeSocketCollection", "Collection")

        self.outputs.new("NodeSocketColor", "Motion Vectors")
        self.outputs.new("NodeSocketColor", "Visibility")

    def draw_buttons(self, context, layout):
        layout.prop(self, "src")

    def execute(self, context, collection):
        mv, vis = motion.render_motion_vectors(
            context.depsgraph,
            collection=collection if self.src == 'collection' else None,
        )
        # Convert top-to-bottom motion outputs to bottom-to-top node socket image convention.
        mv_rgba = np.zeros((mv.shape[0], mv.shape[1], 4), dtype=np.float32)
        mv_rgba[..., :3] = np.flipud(mv)
        mv_rgba[..., 3] = 1.0
        vis_rgba = np.repeat(np.flipud(vis)[..., None], 4, axis=-1).astype(np.float32)
        vis_rgba[..., 3] = 1.0
        context.update(mv_rgba)
        return {
            'Motion Vectors': mv_rgba,
            'Visibility': vis_rgba,
        }


class PreRenderEevee(bpy.types.Operator):
    """Pre-render the active scene with Blender's EEVEE engine into the cache directory."""

    bl_idname = "dream_textures.prerender_eevee"
    bl_label = "Pre-render EEVEE"
    bl_description = "Temporarily render the scene using EEVEE and save frames to the cache directory"

    cache_dir: bpy.props.StringProperty(name="Cache Directory", default="", subtype='DIR_PATH')
    animation: bpy.props.BoolProperty(name="Animation", default=False)

    def execute(self, context):
        try:
            out_dir = eevee.prerender_eevee(
                context.scene,
                cache_dir=self.cache_dir,
                animation=self.animation,
            )
            self.report({'INFO'}, f"Pre-rendered EEVEE output saved to {out_dir}")
            return {'FINISHED'}
        except Exception as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}


class NodeAnnotationEevee(DreamTexturesNode):
    bl_idname = "dream_textures.node_annotation_eevee"
    bl_label = "EEVEE Render"

    mode: bpy.props.EnumProperty(
        name="Mode",
        items=(
            ('LIVE', 'Live (EEVEE Viewport)', 'Render offscreen using EEVEE viewport material shading'),
            ('PRERENDER', 'Pre-rendered Cache', 'Load full-quality pre-rendered EEVEE PNG frames from cache'),
        ),
        default='LIVE',
    )
    use_scene_lights: bpy.props.BoolProperty(
        name="Scene Lights",
        default=True,
        description="Use scene lights in Live EEVEE viewport rendering",
    )
    use_scene_world: bpy.props.BoolProperty(
        name="Scene World",
        default=True,
        description="Use scene world lighting in Live EEVEE viewport rendering",
    )
    use_color_management: bpy.props.BoolProperty(
        name="Color Management",
        default=True,
        description="Apply scene view color management and convert back to Linear",
    )
    cache_dir: bpy.props.StringProperty(
        name="Cache Directory",
        default="",
        subtype='DIR_PATH',
        description="Directory for pre-rendered EEVEE PNG frames (defaults to system temp directory when blank)",
    )

    def init(self, context):
        self.outputs.new("NodeSocketColor", "Color")
        self.outputs.new("NodeSocketColor", "Depth")

    def draw_buttons(self, context, layout):
        layout.prop(self, "mode", text="")
        if self.mode == 'LIVE':
            layout.prop(self, "use_scene_lights")
            layout.prop(self, "use_scene_world")
            layout.prop(self, "use_color_management")
        else:
            layout.prop(self, "cache_dir", text="Cache")
            row = layout.row(align=True)
            op_still = row.operator(PreRenderEevee.bl_idname, text="Render Frame", icon='RENDER_STILL')
            op_still.cache_dir = self.cache_dir
            op_still.animation = False
            op_anim = row.operator(PreRenderEevee.bl_idname, text="Render Animation", icon='RENDER_ANIMATION')
            op_anim.cache_dir = self.cache_dir
            op_anim.animation = True

    def execute(self, context):
        need_color = self.outputs['Color'].is_linked or not self.outputs['Depth'].is_linked
        need_depth = self.outputs['Depth'].is_linked

        color = None
        depth_map = None

        if need_color:
            if self.mode == 'PRERENDER':
                color = eevee.load_prerendered_eevee_frame(context.depsgraph, cache_dir=self.cache_dir)
            else:
                color = eevee.render_eevee_color(
                    context.depsgraph,
                    use_scene_lights=self.use_scene_lights,
                    use_scene_world=self.use_scene_world,
                    use_color_management=self.use_color_management,
                )
            context.update(color)

        if need_depth:
            depth_map = depth.render_depth_map(context.depsgraph, invert=True)

        return {
            'Color': color,
            'Depth': depth_map,
        }