import gc
import inspect
import logging
import os

from ..models import (
    Checkpoint,
    ModelConfig,
    Scheduler,
    infer_diffusers_controlnet_config,
    inspect_checkpoint_safetensors,
    inspect_controlnet_safetensors,
)

logger = logging.getLogger(__name__)


def _diffusers_version_tuple():
    import diffusers

    parts = []
    for part in diffusers.__version__.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def _has_fp16_variant_files(model_path: str) -> bool:
    for search_dir in (model_path, os.path.join(model_path, "unet")):
        if not os.path.isdir(search_dir):
            continue
        try:
            if any(".fp16." in name for name in os.listdir(search_dir)):
                return True
        except OSError:
            continue
    return False


def _from_pretrained_with_variant_fallback(loader, model_path: str, half_precision: bool, **kwargs):
    has_fp16 = _has_fp16_variant_files(model_path)
    if half_precision and has_fp16:
        try:
            return loader(model_path, variant="fp16", **kwargs)
        except OSError:
            return loader(model_path, **kwargs)
    try:
        return loader(model_path, **kwargs)
    except OSError:
        if not half_precision:
            logger.warning(f"Can't load fp32 weights for model {model_path}, attempting to load fp16 instead")
        return loader(model_path, variant="fp16", **kwargs)


def _clear_device_cache():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def cache_check(*, exists_callback=None):
    def decorator(func):
        def wrapper(cache, model, *args, **kwargs):
            if model in cache:
                r = cache[model]
                if exists_callback is not None:
                    r = cache[model] = exists_callback(cache, model, r, *args, **kwargs)
            else:
                r = cache[model] = func(cache, model, *args, **kwargs)
            return r
        return wrapper
    return decorator


def _load_diffusers_controlnet_safetensors(path: str, half_precision: bool):
    from diffusers import ControlNetModel
    from safetensors.torch import load_file
    import torch

    state_dict = load_file(path, device="cpu")
    config = infer_diffusers_controlnet_config({k: tuple(v.shape) for k, v in state_dict.items()})

    try:
        from accelerate import init_empty_weights
    except ImportError:
        init_empty_weights = None

    if init_empty_weights is not None:
        with init_empty_weights():
            control_net_model = ControlNetModel(**config)
        try:
            control_net_model.load_state_dict(state_dict, assign=True)
        except TypeError:
            control_net_model = ControlNetModel(**config)
            control_net_model.load_state_dict(state_dict)
    else:
        control_net_model = ControlNetModel(**config)
        control_net_model.load_state_dict(state_dict)

    target_dtype = torch.float16 if half_precision else torch.float32
    control_net_model = control_net_model.to(target_dtype)
    control_net_model.eval()
    return control_net_model


@cache_check()
def _load_controlnet_model(cache, model, half_precision):
    from diffusers import ControlNetModel
    import torch

    if isinstance(model, Checkpoint):
        path = model.path
        config = model.config
    else:
        path = model
        config = None

    if not os.path.exists(path):
        raise FileNotFoundError(f"Can't locate ControlNet model: {path}")

    dtype = torch.float16 if half_precision else torch.float32

    if os.path.isdir(path):
        return _from_pretrained_with_variant_fallback(
            ControlNetModel.from_pretrained,
            path,
            half_precision,
            torch_dtype=dtype,
        )

    if path.lower().endswith(".safetensors"):
        info = inspect_controlnet_safetensors(path)
        if info.format == "diffusers":
            return _load_diffusers_controlnet_safetensors(path, half_precision)
        if config is None or config == ModelConfig.AUTO_DETECT:
            config = info.model_config

    config_file = config.original_config if isinstance(config, ModelConfig) else config
    cn_kwargs = {"torch_dtype": dtype}
    if config_file is not None:
        if _diffusers_version_tuple() >= (0, 28, 0):
            cn_kwargs["original_config"] = config_file
        else:
            cn_kwargs["config_file"] = config_file

    control_net_model = ControlNetModel.from_single_file(path, **cn_kwargs)
    control_net_model = control_net_model.to(dtype)
    return control_net_model



def _public_diffusers_config_repo(config):
    """Map a ModelConfig to a publicly reachable diffusers config repo.

    diffusers>=0.40 resolves the default config repo from the checkpoint
    (e.g. stabilityai/stable-diffusion-2-1) and fetches JSON configs from the
    Hub. Those stabilityai SD2 repos now return 401, so pass an explicit
    public config repo instead.
    """
    if not isinstance(config, ModelConfig):
        return None
    match config:
        case ModelConfig.STABLE_DIFFUSION_1 | ModelConfig.STABLE_DIFFUSION_1_INPAINTING:
            return "stable-diffusion-v1-5/stable-diffusion-v1-5"
        case ModelConfig.STABLE_DIFFUSION_2_DEPTH:
            # The depth model's original config is epsilon-prediction, not v-prediction.
            return "sd2-community/stable-diffusion-2-depth"
        case (ModelConfig.STABLE_DIFFUSION_2_BASE | ModelConfig.STABLE_DIFFUSION_2 |
              ModelConfig.STABLE_DIFFUSION_2_INPAINTING):
            return "sd2-community/stable-diffusion-2-1"
        case ModelConfig.STABLE_DIFFUSION_XL_BASE | ModelConfig.STABLE_DIFFUSION_XL_INPAINTING:
            return "stabilityai/stable-diffusion-xl-base-1.0"
        case ModelConfig.STABLE_DIFFUSION_XL_REFINER:
            return "stabilityai/stable-diffusion-xl-refiner-1.0"
        case _:
            return None


def _load_checkpoint(model_class, checkpoint, dtype, **kwargs):
    import diffusers

    if isinstance(checkpoint, Checkpoint):
        model_path = checkpoint.path
        config = checkpoint.config
    else:
        model_path = checkpoint
        config = ModelConfig.AUTO_DETECT

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Can't locate checkpoint: {model_path}")

    in_channels = None
    if os.path.isfile(model_path) and model_path.lower().endswith(".safetensors"):
        info = inspect_checkpoint_safetensors(model_path)
        if config is None or config == ModelConfig.AUTO_DETECT:
            config = info.model_config
        in_channels = info.in_channels

    config_file = config.original_config if isinstance(config, ModelConfig) else config

    if hasattr(model_class, "from_single_file"):
        target_cls = model_class
        use_from_pipe = False
    else:
        # AutoPipeline classes don't implement from_single_file directly; load with the concrete
        # pipeline class matching the checkpoint architecture, then adapt via from_pipe().
        use_from_pipe = hasattr(model_class, "from_pipe")
        target_cls = config.pipeline if isinstance(config, ModelConfig) else None
        if target_cls is None or not hasattr(target_cls, "from_single_file"):
            target_cls = diffusers.StableDiffusionPipeline

    single_file_kwargs = {}
    try:
        params = inspect.signature(target_cls.__init__).parameters
    except (ValueError, TypeError):
        params = {}
    if "safety_checker" in params:
        single_file_kwargs["safety_checker"] = None
    if "requires_safety_checker" in params:
        single_file_kwargs["requires_safety_checker"] = False
    if _diffusers_version_tuple() < (0, 28, 0):
        single_file_kwargs["load_safety_checker"] = False
    if dtype is not None:
        single_file_kwargs["torch_dtype"] = dtype
    if config_file is not None:
        if _diffusers_version_tuple() >= (0, 28, 0):
            single_file_kwargs["original_config"] = config_file
        else:
            single_file_kwargs["original_config_file"] = config_file
    if in_channels is not None and in_channels != 4:
        single_file_kwargs["num_in_channels"] = in_channels
    if "config" not in kwargs and "config" not in single_file_kwargs:
        config_repo = _public_diffusers_config_repo(config)
        if config_repo is not None:
            single_file_kwargs["config"] = config_repo

    if not use_from_pipe:
        return target_cls.from_single_file(
            model_path,
            **single_file_kwargs,
            **kwargs,
        )

    pipe = target_cls.from_single_file(model_path, **single_file_kwargs)
    if dtype is not None:
        pipe.to(dtype=dtype)
    if use_from_pipe:
        pipe = model_class.from_pipe(pipe, **kwargs)
    return pipe


def _convert_pipe(cache, model, pipe, model_class, half_precision, scheduler, **kwargs):
    if model_class.__name__ not in {
        # some tasks are not supported by auto pipeline
        "DreamTexturesDepth2ImgPipeline",
        "StableDiffusionUpscalePipeline",
    }:
        pipe = model_class.from_pipe(pipe, **kwargs)
    scheduler.create(pipe)
    return pipe


@cache_check(exists_callback=_convert_pipe)
def _load_pipeline(cache, model, model_class, half_precision, scheduler, **kwargs):
    import torch

    dtype = torch.float16 if half_precision else torch.float32
    model_path = model.path if isinstance(model, Checkpoint) else model

    if os.path.isdir(model_path):
        pipe = _from_pretrained_with_variant_fallback(
            model_class.from_pretrained,
            model_path,
            half_precision,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
            **kwargs,
        )
        scheduler.create(pipe)
        return pipe

    pipe = _load_checkpoint(model_class, model, dtype, **kwargs)
    scheduler.create(pipe)
    return pipe


def load_model(self, model_class, model, optimizations, scheduler, controlnet=None, sdxl_refiner_model=None, **kwargs):
    from diffusers import StableDiffusionXLPipeline, AutoPipelineForImage2Image
    try:
        from diffusers import MultiControlNetModel
    except ImportError:
        from diffusers.pipelines.controlnet.multicontrolnet import MultiControlNetModel

    device = self.choose_device(optimizations)
    half_precision = optimizations.can_use_half(device)
    invalidation_properties = (device, half_precision, optimizations.cpu_offloading(device), controlnet is not None)

    # determine models to be removed from cache
    if not hasattr(self, "_pipe") or self._pipe is None or self._pipe[0] != invalidation_properties:
        model_cache = {}
        self._pipe = (invalidation_properties, model_cache)
        _clear_device_cache()
    else:
        model_cache = self._pipe[1]
        expected_models = {model}
        if sdxl_refiner_model is not None:
            expected_models.add(sdxl_refiner_model)
        if controlnet is not None:
            expected_models.update(name for name in controlnet)
        clear_models = set(model_cache).difference(expected_models)
        for name in clear_models:
            model_cache.pop(name)
        for pipe in model_cache.values():
            if isinstance(getattr(pipe, "controlnet", None), MultiControlNetModel):
                # make sure no longer needed ControlNetModels are cleared
                # the MultiControlNetModel container will be remade
                pipe.controlnet = None
        if len(clear_models) > 0:
            _clear_device_cache()

    # load or obtain models from cache
    if controlnet is not None:
        kwargs["controlnet"] = MultiControlNetModel([
            _load_controlnet_model(model_cache, name, half_precision) for name in controlnet
        ])
    if not isinstance(scheduler, Scheduler):
        try:
            scheduler = Scheduler[scheduler]
        except KeyError:
            raise ValueError(f"scheduler expected one of {[s.name for s in Scheduler]}, got {repr(scheduler)}")
    pipe = _load_pipeline(model_cache, model, model_class, half_precision, scheduler, **kwargs)
    if isinstance(pipe, StableDiffusionXLPipeline) and sdxl_refiner_model is not None:
        return pipe, _load_pipeline(model_cache, sdxl_refiner_model, AutoPipelineForImage2Image, half_precision, scheduler, **kwargs)
    elif sdxl_refiner_model is not None:
        if model_cache.pop(sdxl_refiner_model, None) is not None:
            # refiner was previously used and left enabled but is not compatible with the now selected model
            _clear_device_cache()
        # the caller expects a tuple since refiner was defined
        return pipe, None
    return pipe
