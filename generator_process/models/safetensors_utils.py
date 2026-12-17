from dataclasses import dataclass
import json
import os
import struct
from typing import Dict, List, Optional, Tuple

from .model_config import ModelConfig
from .model_type import ModelType

CHECKPOINT_EXTENSIONS = (".safetensors", ".ckpt")
CONTROLNET_EXTENSIONS = (".safetensors", ".pth", ".pt", ".ckpt")
_MAX_HEADER_SIZE = 256 * 1024 * 1024  # 256 MB safety bound


@dataclass(frozen=True)
class CheckpointInfo:
    model_config: ModelConfig
    model_type: ModelType
    in_channels: Optional[int]
    arch_label: str


@dataclass(frozen=True)
class ControlNetInfo:
    model_config: ModelConfig
    format: str  # "diffusers", "ldm", "directory", "unknown"
    arch_label: str


@dataclass(frozen=True)
class DiscoveredModel:
    id: str
    name: str
    path: str
    model_type: ModelType
    model_config: ModelConfig
    arch_label: str


def read_safetensors_header(path: str) -> Dict[str, dict]:
    """Read only the JSON header of a .safetensors file without loading weights."""
    with open(path, "rb") as f:
        size_bytes = f.read(8)
        if len(size_bytes) < 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        header_size = struct.unpack("<Q", size_bytes)[0]
        if header_size == 0 or header_size > _MAX_HEADER_SIZE:
            raise ValueError(f"Invalid safetensors header size ({header_size}): {path}")
        header_bytes = f.read(header_size)
        if len(header_bytes) < header_size:
            raise ValueError(f"Truncated safetensors header: {path}")
        return json.loads(header_bytes.decode("utf-8"))


def _tensor_shape(header: Dict[str, dict], key: str) -> Optional[List[int]]:
    entry = header.get(key)
    if isinstance(entry, dict) and "shape" in entry:
        return entry["shape"]
    return None


def inspect_checkpoint_safetensors(path: str) -> CheckpointInfo:
    """Detect Stable Diffusion architecture and task type from a .safetensors header."""
    try:
        header = read_safetensors_header(path)
    except Exception:
        return CheckpointInfo(
            model_config=ModelConfig.AUTO_DETECT,
            model_type=ModelType.UNSPECIFIED_CHECKPOINT,
            in_channels=None,
            arch_label="Checkpoint",
        )

    in_channels: Optional[int] = None
    in_shape = _tensor_shape(header, "model.diffusion_model.input_blocks.0.0.weight")
    if in_shape is None:
        in_shape = _tensor_shape(header, "conv_in.weight")
    if in_shape is not None and len(in_shape) >= 2:
        in_channels = int(in_shape[1])

    # SDXL Base: has second text encoder (conditioner.embedders.1.*)
    has_sdxl_base = (
        "conditioner.embedders.1.model.transformer.resblocks.9.mlp.c_proj.bias" in header
        or any(k.startswith("conditioner.embedders.1.") for k in header.keys())
    )
    if has_sdxl_base:
        if in_channels == 9:
            return CheckpointInfo(
                model_config=ModelConfig.STABLE_DIFFUSION_XL_INPAINTING,
                model_type=ModelType.INPAINTING,
                in_channels=in_channels,
                arch_label="SDXL Inpainting",
            )
        return CheckpointInfo(
            model_config=ModelConfig.STABLE_DIFFUSION_XL_BASE,
            model_type=ModelType.PROMPT_TO_IMAGE,
            in_channels=in_channels,
            arch_label="SDXL",
        )

    # SDXL Refiner: single OpenCLIP embedder + 2560-dim label_emb
    label_emb_shape = _tensor_shape(header, "model.diffusion_model.label_emb.0.0.weight")
    has_sdxl_refiner = (
        "conditioner.embedders.0.model.transformer.resblocks.9.mlp.c_proj.bias" in header
        or (label_emb_shape is not None and len(label_emb_shape) >= 2 and label_emb_shape[1] == 2560)
    )
    if has_sdxl_refiner:
        return CheckpointInfo(
            model_config=ModelConfig.STABLE_DIFFUSION_XL_REFINER,
            model_type=ModelType.PROMPT_TO_IMAGE,
            in_channels=in_channels,
            arch_label="SDXL Refiner",
        )

    # Check cross-attention dimension to distinguish SD 1.x (768) vs SD 2.x (1024)
    cross_attn_dim: Optional[int] = None
    for key in (
        "model.diffusion_model.input_blocks.2.1.transformer_blocks.0.attn2.to_k.weight",
        "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight",
        "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight",
    ):
        shape = _tensor_shape(header, key)
        if shape is not None and len(shape) >= 2:
            cross_attn_dim = int(shape[-1])
            break

    if cross_attn_dim == 1024:
        if in_channels == 5:
            return CheckpointInfo(
                model_config=ModelConfig.STABLE_DIFFUSION_2_DEPTH,
                model_type=ModelType.DEPTH,
                in_channels=in_channels,
                arch_label="SD 2 Depth",
            )
        if in_channels == 7:
            return CheckpointInfo(
                model_config=ModelConfig.AUTO_DETECT,
                model_type=ModelType.UPSCALING,
                in_channels=in_channels,
                arch_label="SD 2 Upscaler",
            )
        if in_channels == 9:
            return CheckpointInfo(
                model_config=ModelConfig.STABLE_DIFFUSION_2_INPAINTING,
                model_type=ModelType.INPAINTING,
                in_channels=in_channels,
                arch_label="SD 2 Inpainting",
            )
        if "v_pred" in header:
            return CheckpointInfo(
                model_config=ModelConfig.STABLE_DIFFUSION_2,
                model_type=ModelType.PROMPT_TO_IMAGE,
                in_channels=in_channels,
                arch_label="SD 2.1 (v-pred)",
            )
        return CheckpointInfo(
            model_config=ModelConfig.STABLE_DIFFUSION_2_BASE,
            model_type=ModelType.PROMPT_TO_IMAGE,
            in_channels=in_channels,
            arch_label="SD 2.x",
        )

    if cross_attn_dim == 768:
        if in_channels == 9:
            return CheckpointInfo(
                model_config=ModelConfig.STABLE_DIFFUSION_1_INPAINTING,
                model_type=ModelType.INPAINTING,
                in_channels=in_channels,
                arch_label="SD 1.5 Inpainting",
            )
        return CheckpointInfo(
            model_config=ModelConfig.STABLE_DIFFUSION_1,
            model_type=ModelType.PROMPT_TO_IMAGE,
            in_channels=in_channels,
            arch_label="SD 1.5",
        )

    detected_type = ModelType(in_channels) if in_channels is not None else ModelType.UNSPECIFIED_CHECKPOINT
    if detected_type == ModelType.UNKNOWN:
        detected_type = ModelType.UNSPECIFIED_CHECKPOINT
    return CheckpointInfo(
        model_config=ModelConfig.AUTO_DETECT,
        model_type=detected_type,
        in_channels=in_channels,
        arch_label="Checkpoint",
    )


def inspect_controlnet_safetensors(path: str) -> ControlNetInfo:
    """Detect ControlNet weight format (Diffusers vs LDM) and base architecture from a .safetensors header."""
    try:
        header = read_safetensors_header(path)
    except Exception:
        return ControlNetInfo(
            model_config=ModelConfig.CONTROL_NET_1_5,
            format="unknown",
            arch_label="ControlNet",
        )

    keys = set(header.keys())

    # Format A: Diffusers ControlNetModel single-file safetensors (common in ComfyUI, especially SDXL)
    if "conv_in.weight" in keys and (
        "controlnet_down_blocks.0.weight" in keys
        or "controlnet_cond_embedding.conv_in.weight" in keys
    ):
        cross_attn_dim = _find_diffusers_cross_attn_dim(header)
        if "add_embedding.linear_1.weight" in keys or cross_attn_dim == 2048:
            return ControlNetInfo(ModelConfig.CONTROL_NET_XL, "diffusers", "ControlNet (SDXL)")
        if cross_attn_dim == 1024:
            return ControlNetInfo(ModelConfig.CONTROL_NET_2_1, "diffusers", "ControlNet (SD 2.1)")
        return ControlNetInfo(ModelConfig.CONTROL_NET_1_5, "diffusers", "ControlNet (SD 1.5)")

    # Format B: Original LDM / ControlNet safetensors (with or without 'control_model.' prefix)
    prefix = ""
    if "control_model.input_blocks.0.0.weight" in keys:
        prefix = "control_model."
    elif "input_blocks.0.0.weight" in keys:
        prefix = ""
    else:
        return ControlNetInfo(ModelConfig.CONTROL_NET_1_5, "unknown", "ControlNet")

    if f"{prefix}label_emb.0.0.weight" in keys:
        return ControlNetInfo(ModelConfig.CONTROL_NET_XL, "ldm", "ControlNet (SDXL)")

    for key in (
        f"{prefix}input_blocks.2.1.transformer_blocks.0.attn2.to_k.weight",
        f"{prefix}input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight",
        f"{prefix}input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight",
    ):
        shape = _tensor_shape(header, key)
        if shape is not None and len(shape) >= 2:
            dim = int(shape[-1])
            if dim == 2048:
                return ControlNetInfo(ModelConfig.CONTROL_NET_XL, "ldm", "ControlNet (SDXL)")
            if dim == 1024:
                return ControlNetInfo(ModelConfig.CONTROL_NET_2_1, "ldm", "ControlNet (SD 2.1)")
            if dim == 768:
                return ControlNetInfo(ModelConfig.CONTROL_NET_1_5, "ldm", "ControlNet (SD 1.5)")

    return ControlNetInfo(ModelConfig.CONTROL_NET_1_5, "ldm", "ControlNet (SD 1.5)")


def _find_diffusers_cross_attn_dim(header_or_shapes: Dict[str, dict | List[int] | Tuple[int, ...]]) -> Optional[int]:
    for key, val in header_or_shapes.items():
        if key.endswith("attn2.to_k.weight"):
            shape = val["shape"] if isinstance(val, dict) else val
            if len(shape) >= 2:
                return int(shape[1])
    return None


def infer_diffusers_controlnet_config(tensor_shapes: Dict[str, dict | List[int] | Tuple[int, ...]]) -> dict:
    """
    Infer diffusers.ControlNetModel.__init__ kwargs directly from a Diffusers-format
    ControlNet state dict's tensor shapes (supports SD 1.5, SD 2.1, and SDXL).
    """
    shapes: Dict[str, Tuple[int, ...]] = {
        k: tuple(v["shape"] if isinstance(v, dict) else v)
        for k, v in tensor_shapes.items()
        if k != "__metadata__"
    }

    in_channels = shapes["conv_in.weight"][1]

    # Conditioning embedding channels
    cond_in_shape = shapes.get("controlnet_cond_embedding.conv_in.weight")
    conditioning_channels = cond_in_shape[1] if cond_in_shape is not None else 3
    cond_out_channels: List[int] = []
    if cond_in_shape is not None:
        cond_out_channels.append(cond_in_shape[0])
        block_idx = 1
        while f"controlnet_cond_embedding.blocks.{block_idx}.weight" in shapes:
            cond_out_channels.append(shapes[f"controlnet_cond_embedding.blocks.{block_idx}.weight"][0])
            block_idx += 2
    if not cond_out_channels:
        cond_out_channels = [16, 32, 96, 256]

    # Down blocks, output channels, and transformer layers per block
    block_out_channels: List[int] = []
    down_block_types: List[str] = []
    transformer_layers_per_block: List[int] = []
    use_linear_projection = False

    block_idx = 0
    while f"down_blocks.{block_idx}.resnets.0.conv2.weight" in shapes:
        block_out_channels.append(shapes[f"down_blocks.{block_idx}.resnets.0.conv2.weight"][0])
        if f"down_blocks.{block_idx}.attentions.0.norm.weight" in shapes:
            down_block_types.append("CrossAttnDownBlock2D")
            proj_in = shapes.get(f"down_blocks.{block_idx}.attentions.0.proj_in.weight")
            if proj_in is not None and len(proj_in) == 2:
                use_linear_projection = True
            t_idx = 0
            while f"down_blocks.{block_idx}.attentions.0.transformer_blocks.{t_idx}.norm1.weight" in shapes:
                t_idx += 1
            transformer_layers_per_block.append(max(t_idx, 1))
        else:
            down_block_types.append("DownBlock2D")
            transformer_layers_per_block.append(1)
        block_idx += 1

    # Layers per block
    layers_per_block = 0
    while f"down_blocks.0.resnets.{layers_per_block}.conv1.weight" in shapes:
        layers_per_block += 1
    layers_per_block = max(layers_per_block, 1)

    cross_attention_dim = _find_diffusers_cross_attn_dim(shapes) or 768

    # Attention head counts / dims
    if use_linear_projection:
        # SD 2.1 and SDXL use head_dim=64 -> attention_head_dim=(5, 10, 20, ...)
        attention_head_dim: int | Tuple[int, ...] = tuple(ch // 64 for ch in block_out_channels)
    else:
        attention_head_dim = 8

    # Mid block type
    has_mid_attn = "mid_block.attentions.0.norm.weight" in shapes
    mid_block_type = "UNetMidBlock2DCrossAttn" if has_mid_attn else "UNetMidBlock2D"

    config: dict = {
        "in_channels": in_channels,
        "conditioning_channels": conditioning_channels,
        "down_block_types": tuple(down_block_types),
        "mid_block_type": mid_block_type,
        "block_out_channels": tuple(block_out_channels),
        "layers_per_block": layers_per_block,
        "cross_attention_dim": cross_attention_dim,
        "transformer_layers_per_block": (
            tuple(transformer_layers_per_block)
            if len(set(transformer_layers_per_block)) > 1
            else (transformer_layers_per_block[0] if transformer_layers_per_block else 1)
        ),
        "attention_head_dim": attention_head_dim,
        "use_linear_projection": use_linear_projection,
        "conditioning_embedding_out_channels": tuple(cond_out_channels),
    }

    # SDXL text-time addition embeddings
    if "add_embedding.linear_1.weight" in shapes:
        config["addition_embed_type"] = "text_time"
        config["addition_time_embed_dim"] = 256
        config["projection_class_embeddings_input_dim"] = shapes["add_embedding.linear_1.weight"][1]

    return config


def resolve_comfyui_models_dir(path: str) -> str:
    """
    Normalize the user-selected ComfyUI models directory.
    If the user picked the ComfyUI root directory (containing a `models/` folder
    with `checkpoints` or `controlnet`), automatically resolve to `<path>/models`.
    """
    if not path:
        return ""
    resolved = os.path.normpath(os.path.abspath(os.path.expanduser(path)))
    if not os.path.isdir(resolved):
        return resolved

    direct_subfolders = ("checkpoints", "controlnet", "controlnets")
    if any(os.path.isdir(os.path.join(resolved, sub)) for sub in direct_subfolders):
        return resolved

    nested_models = os.path.join(resolved, "models")
    if os.path.isdir(nested_models) and any(
        os.path.isdir(os.path.join(nested_models, sub)) for sub in direct_subfolders
    ):
        return nested_models

    return resolved


def get_comfyui_subfolders(models_dir: str) -> Tuple[Optional[str], Optional[str]]:
    """Return `(checkpoints_dir, controlnet_dir)` paths if they exist."""
    resolved = resolve_comfyui_models_dir(models_dir)
    if not resolved or not os.path.isdir(resolved):
        return None, None

    checkpoints_dir = os.path.join(resolved, "checkpoints")
    if not os.path.isdir(checkpoints_dir):
        checkpoints_dir = None

    controlnet_dir = os.path.join(resolved, "controlnet")
    if not os.path.isdir(controlnet_dir):
        alt = os.path.join(resolved, "controlnets")
        controlnet_dir = alt if os.path.isdir(alt) else None

    return checkpoints_dir, controlnet_dir


def _detect_diffusers_dir_type(folder: str) -> Tuple[ModelType, str]:
    unet_config = os.path.join(folder, "unet", "config.json")
    config_json = os.path.join(folder, "config.json")
    try:
        if os.path.isfile(unet_config):
            with open(unet_config, "r", encoding="utf-8") as f:
                data = json.load(f)
            in_ch = data.get("in_channels")
            mtype = ModelType(in_ch) if in_ch is not None else ModelType.UNSPECIFIED_CHECKPOINT
            return mtype, "Diffusers"
        if os.path.isfile(config_json):
            with open(config_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("_class_name") == "ControlNetModel":
                return ModelType.CONTROL_NET, "ControlNet (Diffusers)"
    except Exception:
        pass
    return ModelType.UNSPECIFIED_CHECKPOINT, "Diffusers"


def scan_comfyui_models_dir(models_dir: str) -> List[DiscoveredModel]:
    """Scan a ComfyUI `models` folder for checkpoints and controlnets."""
    checkpoints_dir, controlnet_dir = get_comfyui_subfolders(models_dir)
    discovered: List[DiscoveredModel] = []

    if checkpoints_dir is not None:
        visited = set()
        for root, dirs, files in os.walk(checkpoints_dir, followlinks=True):
            real_root = os.path.realpath(root)
            if real_root in visited:
                dirs[:] = []
                continue
            visited.add(real_root)

            # Skip hidden directories
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))

            # If this directory itself is a Diffusers pipeline folder, record it and don't descend
            if root != checkpoints_dir and os.path.isfile(os.path.join(root, "model_index.json")):
                rel_name = os.path.relpath(root, checkpoints_dir).replace(os.sep, "/")
                mtype, label = _detect_diffusers_dir_type(root)
                discovered.append(
                    DiscoveredModel(
                        id=rel_name,
                        name=rel_name,
                        path=root,
                        model_type=mtype,
                        model_config=ModelConfig.AUTO_DETECT,
                        arch_label=label,
                    )
                )
                dirs[:] = []
                continue

            for filename in sorted(files):
                if filename.startswith("."):
                    continue
                ext = os.path.splitext(filename)[1].lower()
                if ext not in CHECKPOINT_EXTENSIONS:
                    continue
                full_path = os.path.join(root, filename)
                rel_name = os.path.relpath(full_path, checkpoints_dir).replace(os.sep, "/")
                if ext == ".safetensors":
                    info = inspect_checkpoint_safetensors(full_path)
                    model_config = info.model_config
                    model_type = info.model_type
                    arch_label = info.arch_label
                else:
                    model_config = ModelConfig.AUTO_DETECT
                    model_type = ModelType.UNSPECIFIED_CHECKPOINT
                    arch_label = "Checkpoint"
                discovered.append(
                    DiscoveredModel(
                        id=rel_name,
                        name=rel_name,
                        path=full_path,
                        model_type=model_type,
                        model_config=model_config,
                        arch_label=arch_label,
                    )
                )

    if controlnet_dir is not None:
        visited = set()
        for root, dirs, files in os.walk(controlnet_dir, followlinks=True):
            real_root = os.path.realpath(root)
            if real_root in visited:
                dirs[:] = []
                continue
            visited.add(real_root)

            dirs[:] = sorted(d for d in dirs if not d.startswith("."))

            # Diffusers ControlNet folder inside controlnet/
            if root != controlnet_dir and os.path.isfile(os.path.join(root, "config.json")):
                rel_name = os.path.relpath(root, controlnet_dir).replace(os.sep, "/")
                discovered.append(
                    DiscoveredModel(
                        id=rel_name,
                        name=rel_name,
                        path=root,
                        model_type=ModelType.CONTROL_NET,
                        model_config=ModelConfig.AUTO_DETECT,
                        arch_label="ControlNet",
                    )
                )
                dirs[:] = []
                continue

            for filename in sorted(files):
                if filename.startswith("."):
                    continue
                ext = os.path.splitext(filename)[1].lower()
                if ext not in CONTROLNET_EXTENSIONS:
                    continue
                full_path = os.path.join(root, filename)
                rel_name = os.path.relpath(full_path, controlnet_dir).replace(os.sep, "/")
                if ext == ".safetensors":
                    info = inspect_controlnet_safetensors(full_path)
                    model_config = info.model_config
                    arch_label = info.arch_label
                else:
                    model_config = ModelConfig.CONTROL_NET_1_5
                    arch_label = "ControlNet"
                discovered.append(
                    DiscoveredModel(
                        id=rel_name,
                        name=rel_name,
                        path=full_path,
                        model_type=ModelType.CONTROL_NET,
                        model_config=model_config,
                        arch_label=arch_label,
                    )
                )

    return discovered
