import bpy
from ..node import DreamTexturesNode
from ..annotations import depth
from ..annotations import normal
from ..annotations import openpose
from ..annotations import ade20k
from ..annotations import viewport
from ..annotations import motion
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