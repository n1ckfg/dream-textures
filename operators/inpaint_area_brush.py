import bpy

_reset_brush_name = None
_reset_blend_mode = 'MIX'
_reset_curve_preset = 'CUSTOM'
_reset_strength = 1.0


def _get_image_paint_brush(context):
    image_paint = getattr(context.tool_settings, "image_paint", None)
    if image_paint is not None and image_paint.brush is not None:
        return image_paint.brush
    return bpy.data.brushes.get("TexDraw")


def _get_unified_paint_settings(context):
    image_paint = getattr(context.tool_settings, "image_paint", None)
    if image_paint is not None and hasattr(image_paint, "unified_paint_settings"):
        return image_paint.unified_paint_settings
    return getattr(context.tool_settings, "unified_paint_settings", None)


def _get_curve_preset(brush):
    if hasattr(brush, "curve_distance_falloff_preset"):
        return brush.curve_distance_falloff_preset
    return getattr(brush, "curve_preset", 'CUSTOM')


def _set_curve_preset(brush, value):
    if hasattr(brush, "curve_distance_falloff_preset"):
        brush.curve_distance_falloff_preset = value
    elif hasattr(brush, "curve_preset"):
        brush.curve_preset = value


class InpaintAreaBrushActivated(bpy.types.GizmoGroup):
    bl_idname = "dream_textures.inpaint_area_brush_activated"
    bl_label = "Inpaint Area Brush Activated"
    bl_space_type = 'IMAGE_EDITOR'
    bl_context_mode = 'PAINT'
    bl_region_type = 'WINDOW'

    def setup(self, context):
        global _reset_brush_name, _reset_blend_mode, _reset_curve_preset, _reset_strength
        brush = _get_image_paint_brush(context)
        if brush is None:
            _reset_brush_name = None
            return
        _reset_brush_name = brush.name
        _reset_blend_mode = brush.blend
        _reset_curve_preset = _get_curve_preset(brush)
        _reset_strength = brush.strength

        def set_blend():
            b = bpy.data.brushes.get(_reset_brush_name) if _reset_brush_name else None
            if b is None and bpy.context is not None:
                b = _get_image_paint_brush(bpy.context)
            if b is not None:
                b.blend = "ERASE_ALPHA"
                _set_curve_preset(b, "CONSTANT")
                b.strength = 1.0
            if hasattr(bpy.ops.paint, "brush_select"):
                try:
                    bpy.ops.paint.brush_select(image_tool='DRAW', toggle=False)
                except Exception:
                    pass
            return None

        bpy.app.timers.register(set_blend)

    def __del__(self):
        if not _reset_brush_name:
            return
        try:
            brush = bpy.data.brushes.get(_reset_brush_name)
            if brush is not None:
                brush.blend = _reset_blend_mode
                _set_curve_preset(brush, _reset_curve_preset)
                brush.strength = _reset_strength
        except Exception:
            pass


class InpaintAreaBrush(bpy.types.WorkSpaceTool):
    bl_space_type = 'IMAGE_EDITOR'
    bl_context_mode = 'PAINT'

    bl_idname = "dream_textures.inpaint_area_brush"
    bl_label = "Mark Inpaint Area"
    bl_description = "Mark an area for inpainting"
    bl_icon = "brush.paint_texture.mask"
    bl_widget = InpaintAreaBrushActivated.bl_idname

    def draw_settings(self, layout, tool):
        ups = _get_unified_paint_settings(bpy.context)
        if ups is not None:
            layout.prop(ups, 'size')
