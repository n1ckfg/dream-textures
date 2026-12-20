import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty

from ..api.models.temporal import TemporalConfig
from ..generator_process import Generator


motion_source_items = (
    ('auto', 'Auto', 'Use Hybrid when both 3D vectors and source image are available, otherwise whichever is available'),
    ('optical_flow', 'Optical Flow (RAFT / LK)', 'Estimate 2D optical flow on the source image (best for Grease Pencil / 2D cel animation)'),
    ('motion_vectors', '3D Motion Vectors', 'Use exact 3D mesh & camera motion vectors (best for pure 3D scenes)'),
    ('hybrid', 'Hybrid (3D + Optical Flow)', 'Use 3D motion vectors on 3D meshes and optical flow for Grease Pencil / 2D overlays'),
)

cross_frame_attention_items = (
    ('off', 'Off', 'Standard per-frame self-attention'),
    ('prev', 'Previous Frame', 'Attend to the previous frame self-attention keys/values'),
    ('first_prev', 'First + Previous', 'Attend to both the first keyframe and previous frame (prevents long-sequence drift)'),
)


class DreamTexturesTemporalSettings(bpy.types.PropertyGroup):
    """Scene-level settings controlling temporal stability for animated renders."""

    enabled: BoolProperty(
        name="Temporal Stability",
        default=False,
        description="Reduce frame-to-frame boiling across animation frames",
    )
    motion_source: EnumProperty(
        name="Motion Source",
        items=motion_source_items,
        default='auto',
        description="Source used to track motion between consecutive frames",
    )
    noise_advection: FloatProperty(
        name="Noise Advection",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        description="Move initial sampling noise with frame motion on a 2x sub-pixel grid",
    )
    latent_anchor: FloatProperty(
        name="Latent Anchor",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        description="Pull early denoising steps toward the warped previous frame latents",
    )
    anchor_end: FloatProperty(
        name="Anchor End",
        default=0.75,
        min=0.1,
        max=1.0,
        subtype='FACTOR',
        description="Normalized denoising progress where latent anchoring fades to zero",
    )
    cross_frame_attention: EnumProperty(
        name="Cross-Frame Attention",
        items=cross_frame_attention_items,
        default='first_prev',
        description="Share UNet self-attention keys/values across frames for style and detail consistency",
    )
    cross_frame_weight: FloatProperty(
        name="Attention Weight",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        description="Blend strength of cross-frame self-attention",
    )
    stabilize_strength: FloatProperty(
        name="Temporal Stabilize",
        default=0.35,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        description="Post-decode motion-compensated temporal bilateral filter strength",
    )
    stabilize_sigma: FloatProperty(
        name="Stabilize Sigma",
        default=0.04,
        min=0.005,
        max=0.25,
        description="Color similarity threshold for bilateral stabilization (higher blends more aggressively)",
    )
    depth_weighting: BoolProperty(
        name="Depth-Aware Weighting",
        default=False,
        description="Weight temporal effect by camera distance - less blending near camera to reduce ghosting, full effect far away",
    )
    depth_near_factor: FloatProperty(
        name="Near Factor",
        default=0.25,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        description="Temporal effect multiplier at the nearest depth",
    )
    depth_far_factor: FloatProperty(
        name="Far Factor",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        description="Temporal effect multiplier at the farthest depth",
    )

    def to_config(
        self,
        scene,
        session_id: str = "default",
        flow_source=None,
        motion_vectors=None,
        motion_visibility=None,
        depth=None,
    ) -> TemporalConfig:
        return TemporalConfig(
            enabled=bool(self.enabled),
            session_id=session_id,
            frame=int(scene.frame_current),
            frame_start=int(scene.frame_start),
            frame_step=int(scene.frame_step),
            reset=False,
            motion_source=self.motion_source,
            noise_advection=float(self.noise_advection),
            latent_anchor=float(self.latent_anchor),
            anchor_end=float(self.anchor_end),
            cross_frame_attention=self.cross_frame_attention,
            cross_frame_weight=float(self.cross_frame_weight),
            stabilize_strength=float(self.stabilize_strength),
            stabilize_sigma=float(self.stabilize_sigma),
            flow_source=flow_source,
            motion_vectors=motion_vectors,
            motion_visibility=motion_visibility,
            depth=depth,
            depth_weighting=bool(self.depth_weighting),
            depth_near_factor=float(self.depth_near_factor),
            depth_far_factor=float(self.depth_far_factor),
        )


class ResetTemporalState(bpy.types.Operator):
    """Clear cached motion vectors, noise grids, latents, and attention keys."""

    bl_idname = "dream_textures.reset_temporal_state"
    bl_label = "Reset Temporal State"
    bl_description = "Clear cached previous-frame temporal state so the next frame starts a new sequence"
    bl_options = {'REGISTER', 'INTERNAL'}

    def execute(self, context):
        from ..engine.annotations import motion
        motion.reset_motion_cache()
        if Generator._shared_instance is not None and Generator._shared_instance.is_alive():
            try:
                Generator.shared().reset_temporal_state().result()
            except Exception:
                pass
        return {'FINISHED'}


def draw_temporal_settings(layout, context, is_cycles: bool = False):
    """Draw shared temporal stability controls for Cycles and Dream Textures Render Engine."""
    temporal = context.scene.dream_textures_temporal
    layout.use_property_split = True
    layout.use_property_decorate = False

    col = layout.column()
    col.active = temporal.enabled
    col.prop(temporal, "motion_source")

    if is_cycles and temporal.enabled and temporal.motion_source in ('motion_vectors', 'hybrid', 'auto'):
        if not context.view_layer.use_pass_vector:
            box = layout.box()
            box.use_property_split = False
            box.label(text="Vector Pass Disabled", icon="INFO")
            box.label(text="Enable Vector pass for 3D motion vectors (or use Optical Flow)")
            box.prop(context.view_layer, "use_pass_vector")

    col.separator()
    col.prop(temporal, "noise_advection", slider=True)
    col.prop(temporal, "latent_anchor", slider=True)
    if temporal.latent_anchor > 0.0:
        col.prop(temporal, "anchor_end", slider=True)

    col.separator()
    col.prop(temporal, "cross_frame_attention")
    if temporal.cross_frame_attention != 'off':
        col.prop(temporal, "cross_frame_weight", slider=True)

    col.separator()
    col.prop(temporal, "stabilize_strength", slider=True)
    if temporal.stabilize_strength > 0.0:
        col.prop(temporal, "stabilize_sigma")

    col.separator()
    col.prop(temporal, "depth_weighting")
    if temporal.depth_weighting:
        col.prop(temporal, "depth_near_factor", slider=True)
        col.prop(temporal, "depth_far_factor", slider=True)

    layout.separator()
    row = layout.row()
    row.operator(ResetTemporalState.bl_idname, icon="FILE_REFRESH")
