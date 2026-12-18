import bpy
from bpy.props import BoolProperty, CollectionProperty, IntProperty, StringProperty
import importlib.util
import os
from pathlib import Path
import webbrowser

from .absolute_path import absolute_path
from .generator_process.actor import check_dependencies_compatibility
from .operators.install_dependencies import InstallDependencies, UninstallDependencies
from .operators.open_latest_version import OpenLatestVersion
from .ui.presets import RestoreDefaultPresets, default_presets_missing
from .generator_process.models import (
    Checkpoint,
    ModelType,
    get_comfyui_subfolders,
    resolve_comfyui_models_dir,
    scan_comfyui_models_dir,
)


class OpenURL(bpy.types.Operator):
    bl_idname = "dream_textures.open_url"
    bl_label = "Open URL"
    bl_description = "Opens the specified URL in your default web browser"
    bl_options = {"REGISTER", "INTERNAL"}

    url: StringProperty(name="URL")

    def execute(self, context):
        webbrowser.open(self.url)
        return {"FINISHED"}


class OpenModelFolder(bpy.types.Operator):
    bl_idname = "dream_textures.open_model_folder"
    bl_label = "Open Model Folder"
    bl_description = "Reveal the model file in your file browser"
    bl_options = {"REGISTER", "INTERNAL"}

    path: StringProperty(name="Path")

    def execute(self, context):
        if self.path and os.path.exists(self.path):
            target = os.path.dirname(self.path) if os.path.isfile(self.path) else self.path
            try:
                bpy.ops.wm.path_open(filepath=target)
            except Exception:
                webbrowser.open(Path(target).as_uri())
        return {"FINISHED"}


class Model(bpy.types.PropertyGroup):
    bl_label = "Model"
    bl_idname = "dream_textures.Model"

    model: StringProperty(name="Model Path")
    model_base: StringProperty(name="Model Name")
    arch_label: StringProperty(name="Architecture")
    model_type: bpy.props.EnumProperty(
        name="Model Type",
        items=[(t.name, t.name, "") for t in ModelType],
    )


class PREFERENCES_UL_ModelList(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname):
        split = layout.split(factor=0.7)
        split.label(text=item.model_base or os.path.basename(item.model))
        label = item.arch_label
        if not label and ModelType[item.model_type] != ModelType.UNKNOWN:
            label = item.model_type.replace("_", " ").title()
        split.label(text=label)
        open_op = layout.operator(OpenModelFolder.bl_idname, text="", icon="FILE_FOLDER")
        open_op.path = item.model


class checkpoint_lookup:
    _checkpoints = {}
    _controlnets = {}

    @classmethod
    def get(cls, item):
        if item in cls._checkpoints:
            return cls._checkpoints[item]
        return cls._controlnets.get(item, item)

    @classmethod
    def get_controlnet(cls, item):
        if item in cls._controlnets:
            return cls._controlnets[item]
        return cls._checkpoints.get(item, item)


class model_lookup:
    _models = {}
    _controlnet_models = {}
    _scanned_dir = None

    @classmethod
    def get(cls, item):
        if item in cls._models:
            return cls._models[item]
        return cls._controlnet_models.get(item, None)


def _get_preferences(context=None):
    ctx = context or bpy.context
    if ctx is None or not hasattr(ctx, "preferences"):
        return None
    addon = ctx.preferences.addons.get(__package__)
    return addon.preferences if addon is not None else None


def _populate_models_collection(pref, models):
    pref.installed_models.clear()
    for model in models:
        m = pref.installed_models.add()
        m.model = model.path
        m.model_base = model.name
        m.arch_label = model.arch_label
        try:
            m.model_type = model.model_type.name
        except Exception:
            m.model_type = ModelType.UNSPECIFIED_CHECKPOINT.name


def fetch_installed_models(context=None, update_ui_collection=True):
    """Scan the configured ComfyUI models directory and populate model caches."""
    pref = _get_preferences(context)
    if pref is None:
        return []

    raw_dir = bpy.path.abspath(pref.comfyui_models_dir) if pref.comfyui_models_dir else ""
    models_dir = resolve_comfyui_models_dir(raw_dir) if raw_dir else ""

    discovered = scan_comfyui_models_dir(models_dir) if models_dir else []

    checkpoint_lookup._checkpoints.clear()
    checkpoint_lookup._controlnets.clear()
    model_lookup._models.clear()
    model_lookup._controlnet_models.clear()
    model_lookup._scanned_dir = models_dir

    for model in discovered:
        ckpt = Checkpoint(model.path, model.model_config)
        if model.model_type == ModelType.CONTROL_NET:
            checkpoint_lookup._controlnets[model.id] = ckpt
            model_lookup._controlnet_models[model.id] = model
        else:
            checkpoint_lookup._checkpoints[model.id] = ckpt
            model_lookup._models[model.id] = model

    if update_ui_collection:
        try:
            _populate_models_collection(pref, discovered)
        except AttributeError:
            # Blender forbids modifying ID/Preference collections inside Panel.draw().
            # Schedule the UI collection sync on the next timer tick.
            def _deferred_sync():
                p = _get_preferences()
                if p is not None:
                    _populate_models_collection(p, discovered)
                return None
            bpy.app.timers.register(_deferred_sync, first_interval=0.0)

    return discovered


def ensure_models_loaded(context=None):
    """Lazily scan ComfyUI models if not yet loaded or if the configured directory changed."""
    pref = _get_preferences(context)
    if pref is None:
        return
    raw_dir = bpy.path.abspath(pref.comfyui_models_dir) if pref.comfyui_models_dir else ""
    models_dir = resolve_comfyui_models_dir(raw_dir) if raw_dir else ""
    if model_lookup._scanned_dir != models_dir:
        fetch_installed_models(context=context, update_ui_collection=True)


def _on_comfyui_models_dir_update(self, context):
    if self.comfyui_models_dir:
        resolved = resolve_comfyui_models_dir(bpy.path.abspath(self.comfyui_models_dir))
        if resolved and resolved != self.comfyui_models_dir and os.path.isdir(resolved):
            # Avoid recursive update loop if resolve changed e.g. ComfyUI -> ComfyUI/models
            self["comfyui_models_dir"] = resolved
    fetch_installed_models(context)


class SelectComfyUIModelsFolder(bpy.types.Operator):
    bl_idname = "dream_textures.select_comfyui_models_folder"
    bl_label = "Select ComfyUI Models Folder"
    bl_description = "Choose your ComfyUI models folder containing 'checkpoints' and 'controlnet' subfolders"
    bl_options = {"REGISTER", "INTERNAL"}

    directory: StringProperty(
        name="ComfyUI Models Folder",
        description="Select your ComfyUI models directory (or ComfyUI root directory)",
        subtype="DIR_PATH",
    )
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context, event):
        pref = _get_preferences(context)
        if pref is not None and pref.comfyui_models_dir:
            self.directory = pref.comfyui_models_dir
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        pref = _get_preferences(context)
        if pref is None:
            return {"CANCELLED"}

        selected = bpy.path.abspath(self.directory)
        resolved = resolve_comfyui_models_dir(selected)
        if not resolved or not os.path.isdir(resolved):
            self.report({"ERROR"}, f"Folder does not exist: {selected}")
            return {"CANCELLED"}

        if pref.comfyui_models_dir != resolved:
            pref.comfyui_models_dir = resolved
        else:
            fetch_installed_models(context)
        checkpoints_count = len(model_lookup._models)
        controlnets_count = len(model_lookup._controlnet_models)
        checkpoints_dir, controlnet_dir = get_comfyui_subfolders(resolved)
        if checkpoints_dir is None and controlnet_dir is None:
            self.report(
                {"WARNING"},
                f"No 'checkpoints' or 'controlnet' subfolder found in {resolved}",
            )
        else:
            self.report(
                {"INFO"},
                f"Found {checkpoints_count} checkpoint(s) and {controlnets_count} ControlNet(s)",
            )
        return {"FINISHED"}


class RefreshModels(bpy.types.Operator):
    bl_idname = "dream_textures.refresh_models"
    bl_label = "Refresh Models"
    bl_description = "Rescan the ComfyUI models folder for checkpoints and ControlNets"
    bl_options = {"REGISTER", "INTERNAL"}

    def execute(self, context):
        discovered = fetch_installed_models(context)
        checkpoints_count = sum(1 for m in discovered if m.model_type != ModelType.CONTROL_NET)
        controlnets_count = sum(1 for m in discovered if m.model_type == ModelType.CONTROL_NET)
        self.report(
            {"INFO"},
            f"Found {checkpoints_count} checkpoint(s) and {controlnets_count} ControlNet(s)",
        )
        return {"FINISHED"}


class StableDiffusionPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    comfyui_models_dir: StringProperty(
        name="ComfyUI Models Folder",
        description="Path to your ComfyUI models folder (containing 'checkpoints' and 'controlnet' subfolders)",
        subtype="DIR_PATH",
        update=_on_comfyui_models_dir_update,
    )

    installed_models: CollectionProperty(type=Model)
    active_installed_model: IntProperty(name="Active Model", default=0)

    @staticmethod
    def register():
        def _initial_scan():
            fetch_installed_models()
            return None
        bpy.app.timers.register(_initial_scan, first_interval=0.1)

    def draw(self, context):
        layout = self.layout
        ensure_models_loaded(context)

        deps_ok, deps_error = check_dependencies_compatibility()
        has_dependencies = deps_ok

        if deps_ok:
            conflicting_packages = ["wandb", "k_diffusion"]
            conflicting_package_specs = {}
            for package in conflicting_packages:
                spec = importlib.util.find_spec(package)
                if spec is not None:
                    conflicting_package_specs[package] = spec
            if len(conflicting_package_specs) > 0:
                conflicts_box = layout.box()
                conflicts_box.label(text="WARNING", icon="ERROR")
                conflicts_box.label(text=f"The following packages conflict with Dream Textures: {', '.join(conflicting_packages)}")
                conflicts_box.label(text="You may need to run Blender as an administrator to remove these packages")
                conflicts_box.operator(UninstallDependencies.bl_idname, text="Uninstall Conflicting Packages", icon="CANCEL").conflicts = " ".join(conflicting_packages)
                conflicts_box.label(text="If the button above fails, you can remove the following folders manually:")
                for package in conflicting_packages:
                    if package not in conflicting_package_specs:
                        continue
                    location = conflicting_package_specs[package].submodule_search_locations[0]
                    conflicts_box.operator(OpenURL.bl_idname, text=f"Open '{location}'").url = f"file://{location}"

            comfy_box = layout.box()
            comfy_box.label(text="ComfyUI Models", icon="FILE_FOLDER")
            comfy_box.label(text="Select your ComfyUI models folder to use its checkpoints and ControlNets (.safetensors).")

            action_row = comfy_box.row(align=True)
            action_row.scale_y = 1.3
            action_row.operator(SelectComfyUIModelsFolder.bl_idname, icon="FILE_FOLDER")
            action_row.operator(RefreshModels.bl_idname, text="", icon="FILE_REFRESH")

            comfy_box.prop(self, "comfyui_models_dir", text="Folder")

            if self.comfyui_models_dir:
                resolved = resolve_comfyui_models_dir(bpy.path.abspath(self.comfyui_models_dir))
                checkpoints_dir, controlnet_dir = get_comfyui_subfolders(resolved)
                if not os.path.isdir(resolved):
                    comfy_box.label(text="Selected folder does not exist.", icon="ERROR")
                elif checkpoints_dir is None and controlnet_dir is None:
                    comfy_box.label(text="No 'checkpoints' or 'controlnet' subfolder found in this folder.", icon="ERROR")
                else:
                    checkpoints_count = len(model_lookup._models)
                    controlnets_count = len(model_lookup._controlnet_models)
                    comfy_box.label(
                        text=f"Found {checkpoints_count} checkpoint(s) and {controlnets_count} ControlNet(s)",
                        icon="CHECKMARK" if checkpoints_count > 0 else "INFO",
                    )

            if len(self.installed_models) > 0:
                layout.template_list(
                    PREFERENCES_UL_ModelList.__name__,
                    "dream_textures_installed_models",
                    self,
                    "installed_models",
                    self,
                    "active_installed_model",
                )

                complete_box = layout.box()
                complete_box.label(text="Addon Setup Complete", icon="CHECKMARK")
                complete_box.label(text="To locate the interface:")
                complete_box.label(text="1. Open an Image Editor or Shader Editor space")
                complete_box.label(text="2. Enable 'View' > 'Sidebar'")
                complete_box.label(text="3. Select the 'Dream' tab")

            if default_presets_missing():
                presets_box = layout.box()
                presets_box.label(text="Default Presets", icon="PRESET")
                presets_box.label(text="It looks like you removed some of the default presets.")
                presets_box.label(text="You can restore them here.")
                presets_box.operator(RestoreDefaultPresets.bl_idname, icon="RECOVER_LAST")
        else:
            missing_dependencies_box = layout.box()
            missing_dependencies_box.label(text="Dependencies Missing or Incompatible" if deps_error else "Dependencies Missing", icon="ERROR")
            if deps_error:
                missing_dependencies_box.label(text=deps_error)
                missing_dependencies_box.label(text="Reinstall dependencies for your current Blender Python version (e.g. Development Tools > Install Dependencies).")
            else:
                missing_dependencies_box.label(text="You've likely downloaded source instead of release by accident.")
                missing_dependencies_box.label(text="Follow the instructions to install for your platform.")
            missing_dependencies_box.operator(OpenLatestVersion.bl_idname, text="Download Latest Release")

        contributors_box = layout.box()
        contributors_box.label(text="Contributors", icon="COMMUNITY")
        contributors_box.label(text="Dream Textures is made possible by the contributors on GitHub.")
        contributors_box.operator(OpenURL.bl_idname, text="See All Contributors", icon="URL").url = "https://github.com/carson-katri/dream-textures/graphs/contributors"

        if context.preferences.view.show_developer_ui:
            developer_box = layout.box()
            developer_box.label(text="Development Tools", icon="CONSOLE")
            warn_box = developer_box.box()
            warn_box.label(text="WARNING", icon="ERROR")
            warn_box.label(text="This section is for addon development only.")
            warn_box.label(text="Do not use any operators in this section unless you are setting up a development environment.")
            if has_dependencies:
                warn_box = developer_box.box()
                warn_box.label(text="Dependencies already installed. Only install below if you developing the addon", icon="CHECKMARK")
            developer_box.prop(context.scene, "dream_textures_requirements_path")
            developer_box.operator_context = "INVOKE_DEFAULT"
            developer_box.operator(InstallDependencies.bl_idname, icon="CONSOLE")
