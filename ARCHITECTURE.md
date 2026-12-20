# Dream Textures Architecture

Dream Textures is a Blender add-on that integrates Stable Diffusion and related AI image generation workflows directly into Blender's Shader Editor, Image Editor, 3D Viewport, and Render Pipeline.

To prevent heavy machine learning dependencies (PyTorch, HuggingFace Diffusers, OpenCV, etc.) from polluting Blender's embedded Python runtime or blocking the UI thread, the add-on uses a **Frontend / Actor Subprocess** architecture bridged by an extensible **Backend API**.

---

## High-Level Architecture

```mermaid
flowchart TD
    subgraph Blender ["Blender Main Process (Frontend)"]
        UI["UI Panels & Tools\n(ui/, operators/)"]
        Engine["Custom Render Engine & Node Graph\n(engine/)"]
        CyclesPass["Cycles & EEVEE Render Pass\n(render_pass.py)"]
        Props["PropertyGroups\n(DreamPrompt, ControlNet, TemporalSettings)"]
        API["Pluggable Backend API\n(api/)"]
        DiffBackend["DiffusersBackend\n(diffusers_backend.py)"]
        ActorFE["Generator Actor (FRONTEND)\n(generator_process/actor.py)"]
    end

    subgraph Subprocess [" Isolated Subprocess (__actor__)"]
        ActorBE["Generator Actor (BACKEND)\n(generator_process/actor.py)"]
        Actions["Generator Actions\n(generator_process/actions/)"]
        Temporal["Temporal Stability\n(generator_process/temporal.py)"]
        Deps[".python_dependencies\n(PyTorch, Diffusers, ControlNet, OCIO)"]
    end

    UI --> Props
    Props --> API
    Engine --> API
    CyclesPass --> API
    API --> DiffBackend
    DiffBackend --> ActorFE
    ActorFE <-->|"multiprocessing.Queue\n(Message / Future)"| ActorBE
    ActorBE --> Actions
    Actions --> Temporal
    Actions --> Deps
    Temporal --> Deps
```

---

## Core Architectural Pillars

### 1. Entry Point & Process Guard (`__init__.py`)
When the add-on is loaded by Blender—or re-imported by the spawned background actor process—`__init__.py` inspects `multiprocessing.current_process().name`:
- **Blender Main Process (`name != "__actor__"`)**: Clears stale module caches, registers Blender classes (`CLASSES`, `PREFERENCE_CLASSES`), workspace tools (`TOOLS`), custom `Scene` properties, presets, the custom `DreamTexturesRenderEngine`, the monkey-patched Cycles render pass, and the default `DiffusersBackend`.
- **Actor Subprocess (`name == "__actor__"`)**: Skips all `bpy` registration so the subprocess can import functions and classes from the package without requiring a full Blender UI context.

### 2. Actor Subprocess & IPC (`generator_process/`)
Heavy ML execution and dependency isolation are managed by the `Actor` pattern in `generator_process/`:
- **Dependency Isolation & ABI Verification (`actor.py`)**: On startup, the `__actor__` process prepends `.python_dependencies` (or `.python_dependencies.zip`) to `sys.path` and configures platform-specific DLL directories (e.g., Windows `python3.dll` and MKL binaries). `check_dependencies_compatibility()` verifies `.python_version` and compiled extension ABI tags (`*.cpython-*.so`) against Blender's Python runtime.
- **IPC Queueing & Liveness Safety (`Actor` & `Message`)**:
  - `Generator` subclasses `Actor` and exposes generation, temporal reset (`reset_temporal_state()`), and hub actions as methods.
  - On the `FRONTEND` (Blender), `Actor._setup()` wraps every public method into a sender function that acquires a process lock, verifies `is_alive()`, serializes the method name and arguments into a picklable `Message`, pushes it to `_message_queue`, and returns a `Future` immediately. `Actor.shared()` discards dead instances, and `_send_thread` polls `_response_queue` with timeouts so early subprocess crashes surface as `RuntimeError` instead of hanging.
  - On the `BACKEND` (Subprocess), `_backend_loop()` pulls `Message` objects from `_message_queue`, invokes the target method, and streams yielded values, results, or `TracedError` exceptions back over `_response_queue`.
- **Asynchronous `Future` (`future.py`)**:
  - Supports streaming intermediate responses (such as per-step latent previews) via `add_response_callback`, error handling via `add_exception_callback`, and completion via `add_done_callback`.
  - Automatically marshals callbacks back onto Blender's main thread using `bpy.app.timers.register` so callbacks can safely mutate `bpy.data` and tag UI regions for redraw.
  - Supports cooperative cancellation via `Message.CANCEL` checked between diffusion steps (wired to Blender render `test_break()` polling in `pipeline_nodes.py` and `render_pass.py`).
- **`@RunInSubprocess` Decorator (`generator_process/__init__.py`)**:
  - Allows utility functions outside of `Generator` (such as OpenImageIO resizing or OpenColorIO transforms in `image_utils.py`) to transparently delegate execution to the `__actor__` subprocess when required libraries are only installed in `.python_dependencies` or when native libraries would crash on the frontend thread.

### 3. Pluggable Backend API (`api/`, `diffusers_backend.py`)
Dream Textures decouples its Blender UI and operators from the underlying generation engine via `api.Backend`:
- **`Backend` (`api/backend/backend.py`)**: A `bpy.types.PropertyGroup` base class. Subclasses automatically register a pointer property onto `DreamPrompt` and appear in the UI backend selector. Backends implement:
  - `list_models()`, `list_controlnet_models()`, `list_schedulers()`
  - `generate(arguments: GenerationArguments, step_callback, callback)`
  - `validate(arguments: GenerationArguments)`
  - UI hooks (`draw_prompt`, `draw_advanced`, `draw_speed_optimizations`, `draw_memory_optimizations`)
- **`GenerationArguments`, `Task`, & `TemporalConfig` (`api/models/`)**: Encapsulates all generation parameters in a typed dataclass alongside a sum-type `Task` hierarchy (`PromptToImage`, `ImageToImage`, `Inpaint`, `DepthToImage`, `Outpaint`, `Upscale`) and optional `TemporalConfig` animation settings/motion buffers.
- **`FixItError` (`api/models/fix_it_error.py`)**: Structured validation exception raised by `Backend.validate()` (and projection validators) that embeds an interactive UI solution (`ChangeProperty`, `RunOperator`, or custom `Solution._draw`) rendered directly inside error boxes in the Blender panel.
- **`DiffusersBackend` (`diffusers_backend.py`)**: The built-in local generation backend. It translates `GenerationArguments` and hardware `Optimizations` into calls on `Generator.shared()`.

### 4. Diffusion Pipeline & Hardware Optimizations (`generator_process/actions/`, `generator_process/models/`)
- **Pipeline Caching (`actions/load_model.py`, `models/safetensors_utils.py`)**: Scans the user's configured ComfyUI `models/` folder (`checkpoints/` and `controlnet/`), inspects `.safetensors` headers without loading weights to auto-detect SD 1.5 / SD 2.x / SDXL / Inpainting / Depth architectures and Diffusers vs LDM ControlNet formats, and loads single-file `.safetensors` pipelines and ControlNets (mapped via local `sd_configs/` or inferred directly from tensor shapes). Evicts unused models and triggers `gc.collect()` / CUDA or MPS cache clearing when device, precision, or offload settings change.
- **Seamless Tiling (`actions/prompt_to_image.py`, `actions/detect_seamless/`)**:
  - Patches `nn.Conv2d` and `LoRACompatibleConv` layers in the UNet and VAE to use asymmetric circular padding along the X and/or Y axes.
  - Includes a lightweight PyTorch CNN+GRU model (`detect_seamless/model.npz`) that inspects image borders to automatically detect whether an input image is already seamless on X/Y axes (`SeamlessAxes.AUTO`).
- **Hardware & Memory Optimizations (`models/optimizations.py`, `directml_patches.py`)**:
  - Dynamically detects device capabilities (`cuda`, `mps`, `dml`, `cpu`).
  - Applies `float16` half precision (supported on `cuda`, `dml`, and Apple Silicon `mps`), Scaled Dot-Product Attention (SDP), attention slicing, model/submodule CPU offloading via `accelerate`, channels-last memory format, VAE slicing, custom tiled VAE latent decoding (`upscale_tiler.py`), and DirectML tensor patches.

### 5. Temporal Stability (`generator_process/temporal.py`, `property_groups/temporal.py`)
Reduces frame-to-frame boiling across animated renders for both **3D scenes** and **Grease Pencil / 2D cel animations** without extra pip dependencies:
- **Selectable Motion Sources (`auto`, `optical_flow`, `motion_vectors`, `hybrid`)**:
  - **Optical Flow (`compute_optical_flow`)**: estimates backward flow and Sundaram forward-backward occlusion masks using `torchvision` `RAFT-small` with an automatic pure-PyTorch coarse-to-fine Lucas-Kanade (`_lk_flow`) CPU fallback, tracking redrawn Grease Pencil strokes and 2D inputs.
  - **3D Motion Vectors**: consumes Cycles' `Vector` render pass or `engine/annotations/motion.py` offscreen 3D screen-space vectors and depth-consistency masks.
  - **Hybrid (`build_flow`)**: compares photometric warp error between 3D vectors and optical flow so 3D meshes retain exact geometric motion while empty regions and moving/redrawn 2D overlays switch smoothly to optical flow.
- **Unboiler Primitives & Cross-Frame Self-Attention (`TemporalRunContext`)**:
  - **2× Sub-Pixel Noise Advection (`advance_noise`, `WarpedNoiseState`)**: advects a CPU 2× sub-pixel noise grid with rounding-residual carry-over and collision-free `scatter_reduce_` inheritance while preserving exact $\mathcal{N}(0, 1)$ variance, injected via `randn_tensor` interception.
  - **Early-Step Latent Anchoring (`on_step_end`, `variance_preserving_anchor`)**: blends denoised latents toward warped previous-frame step latents with cosine decay up to `anchor_end` (`0.75`) of the steps actually executed (`pipe._num_timesteps`, so truncated img2img schedules stop anchoring on time). The low band is blended directly; the high band is blended and then rescaled to the current latent's local energy, so warping and blending don't drain the noise level the scheduler expects (which would under-generate detail). The SDXL refiner pass skips the temporal hook.
  - **Cross-Frame Self-Attention (`CrossFrameAttnProcessor`)**: attaches to UNet `attn1` self-attention layers (`off`, `prev`, `first_prev` + `cross_frame_weight`), caching `(K, V)` on CPU in `float16` (for `seq_len <= 4096`) and restoring original attention processors in `finally`.
  - **Temporal Bilateral Stabilization (`stabilize_frame`)**: applies a motion-compensated post-decode bilateral filter (`stabilize_sigma = 0.04`) gated by visibility and color agreement to damp shimmer without ghosting edges.
- **Cross-Frame Session State (`TemporalSession`)**: Cached per `session_id` inside the persistent `Generator` actor, automatically resetting on `frame == frame_start`, non-consecutive frames, resolution/model changes, or `ResetTemporalState`.

### 6. Custom Node-Based Render Engine (`engine/`)
Dream Textures registers a standalone Blender Render Engine (`DreamTexturesRenderEngine`, `bl_idname = "DREAM_TEXTURES"`) backed by a custom node graph (`DreamTexturesNodeTree`), with render-properties integration for `TemporalStabilityEnginePanel` and one-click setup operators (`NewEngineNodeTree`, `NewEeveeEngineNodeTree`):
- **Execution Model (`engine/node_executor.py`)**: Evaluates the node graph lazily starting from `GROUP_OUTPUT`, caching intermediate node outputs per render pass and reporting node progress to Blender's render stats.
- **Node Categories (`engine/nodes/`)**:
  - **Pipeline Nodes (`pipeline_nodes.py`)**: `NodeStableDiffusion` (executes diffusion tasks and attaches `TemporalConfig` with captured viewport/source frames and 3D motion vectors when enabled) and `NodeControlNet` (binds scene collections or images to ControlNet models).
  - **Annotation Nodes & Renderers (`annotation_nodes.py`, `engine/annotations/`)**: Offscreen GPU (`gpu.types.GPUOffScreen`) and scene renderers that generate conditioning and motion maps directly from 3D scene geometry:
    - **Depth (`depth.py`)**: Renders normalized Z-depth buffers using Blender's `gpu` module.
    - **Normal (`normal.py`)**: Renders world/camera-space normal maps.
    - **OpenPose (`openpose.py`)**: Projects tagged Blender Armature bones (`ArmatureOpenPoseData`, `BoneOpenPoseData`) into 2D OpenPose rig skeletons.
    - **ADE20K (`ade20k.py`)**: Renders semantic segmentation color maps from tagged scene objects (`ObjectADE20KData`).
    - **Viewport (`viewport.py`)**: Captures OpenGL viewport renders (including Grease Pencil objects) and provides shared `find_view3d()` viewport lookup.
    - **EEVEE (`eevee.py`, `NodeAnnotationEevee`, `PreRenderEevee`)**: Renders EEVEE-shaded Color and Z-Depth either via live offscreen viewport material shading (`MATERIAL` mode + scene lights/world) or via full-quality pre-rendered EEVEE PNG frame caches (`BLENDER_EEVEE` / `BLENDER_EEVEE_NEXT`).
    - **Motion Vectors (`motion.py`, `NodeAnnotationMotion`)**: Renders 3D screen-space backward motion vectors and depth-consistency visibility masks across deforming/rigid meshes using a Metal/OpenGL `GPUShaderCreateInfo` shader.
  - **Input & Utility Nodes (`input_nodes.py`, `utility_nodes.py`)**: Math, random seed, string manipulation, image cropping/resizing/joining, color correction, branching (`NodeSwitch`), and frame path output nodes.

### 7. 3D Texture Projection & Cycles / EEVEE Render Pass
- **Texture Projection (`operators/project.py`)**:
  - Projects selected edit-mode mesh faces from the active 3D Viewport camera perspective into a `"Projected UVs"` layer.
  - Captures the viewport depth buffer (and optionally viewport color), generates a texture via `DepthToImage` or a Depth `ControlNet`, and assigns a new Principled BSDF material linked to the generated image.
  - Supports **GPU UV Baking** (`bake()`): uses a custom GLSL shader in an offscreen framebuffer to remap pixels from projected screen-space UVs onto the mesh's target UV map.
- **Cycles & EEVEE Render Pass (`render_pass.py`, `ui/panels/render_properties.py`)**:
  - **Cycles**: Monkey-patches `cycles.CyclesRender.update_render_passes` and `cycles.CyclesRender.render` to inject a `"Dream Textures"` RGBA render pass and exposes `TemporalStabilityPanel` under Cycles Render Properties.
  - **EEVEE (`BLENDER_EEVEE` / `BLENDER_EEVEE_NEXT`)**: Uses `bpy.app.handlers` (`render_init`, `render_pre`, `render_post`, `render_write`, `render_cancel`, `render_complete`) with a session-scoped OpenEXR `CompositorNodeOutputFile` pass capture set up in `render_init` (supporting both Blender 4.x `file_slots` and Blender 5.0+ `compositing_node_group` / `file_output_items`), matches and removes captured EXRs per frame, writes the generated output to `"Dream Textures Output"`, keeps a `"Dream Textures"` `CompositorNodeImage` node synced in the Compositor (`ExposeEeveeInCompositor`), optionally re-evaluates single-frame Compositor outputs into `Render Result` (`dream_textures_eevee_recomposite`), and optionally overwrites saved still/animation frames on disk (`dream_textures_eevee_overwrite_output`)—for video formats (`FFMPEG`, `AVI_JPEG`, `AVI_RAW`), buffering generated PNG frames and re-encoding via a temporary `Standard` view-transform VSE scene on `render_complete` to avoid 1-frame compositor lag and double view-transform.
  - Both engines share `_run_dream_textures_generation()` to post-process `"Combined"` and `"Depth"` passes through `ImageToImage` or `DepthToImage` with automatic forward/inverse OpenColorIO scene color management transforms, optionally consuming `"Vector"` passes when temporal stability is enabled.

### 8. Image & Color Management (`image_utils.py`)
Centralizes conversions between Blender data-blocks (`bpy.types.Image`, `bpy.types.RenderPass`), NumPy `NDArray` (`HW`, `HWC`, `NHWC`), PIL images, and disk paths:
- Uses Blender's fast `foreach_get` / `foreach_set` APIs for pixel transfer.
- Re-implements Blender's display/view color management pipeline via `PyOpenColorIO` (exposure, gamma, look, view transform, display device, and inverse transforms) and offloads transformations or `OpenImageIO` operations to the actor subprocess when needed.

---

## Directory & Module Map

```text
dream-textures/
├── __init__.py                 # Add-on entry point, process guard, registration
├── classes.py                  # Central registry of Blender Operators, Panels, and PropertyGroups
├── preferences.py              # Add-on preferences, ComfyUI models folder picker & model discovery
├── diffusers_backend.py        # Default local HuggingFace Diffusers Backend implementation
├── prompt_engineering.py       # Composable prompt structure templates and token definitions
├── image_utils.py              # NumPy <-> Blender/PIL/OIIO image conversions & OCIO color transforms
├── render_pass.py              # Cycles render-pass monkey-patch & EEVEE compositor/handler pass pipeline
├── realtime_viewport.py        # Experimental real-time viewport rendering hook (in development)
├── tools.py                    # Workspace tool registry (InpaintAreaBrush)
├── api/                        # Public Backend API for built-in and third-party backends
│   ├── backend/                # Backend PropertyGroup base class
│   └── models/                 # GenerationArguments, Task sum types, TemporalConfig, FixItError, GenerationResult
├── generator_process/          # Background subprocess Actor framework and ML actions
│   ├── actor.py                # Multiprocessing Queue IPC, dependency & ABI loader, Actor base class
│   ├── future.py               # Thread-safe Future with Blender main-thread callback marshaling
│   ├── temporal.py             # Optical flow / hybrid motion, 2x noise advection, latent anchor, CrossFrameAttn, bilateral stabilize
│   ├── directml_patches.py     # Runtime monkey-patches for DirectML tensor operations
│   ├── actions/                # Subprocess actions (prompt_to_image, inpaint, control_net, upscale, etc.)
│   └── models/                 # Checkpoint, ModelType, ModelConfig, Optimizations, Scheduler, UpscaleTiler
├── engine/                     # Custom Dream Textures RenderEngine and Node Graph system
│   ├── engine.py               # DreamTexturesRenderEngine & armature/object/temporal property panels
│   ├── node_tree.py            # DreamTexturesNodeTree definition
│   ├── node_executor.py        # Lazy DAG evaluator for the render node tree
│   ├── nodes/                  # Pipeline, Input, Annotation, and Utility nodes
│   └── annotations/            # Offscreen GPU renderers for Depth, Normal, Motion Vectors, OpenPose, ADE20K, Viewport, EEVEE
├── operators/                  # Blender operators (DreamTexture, ProjectDreamTexture, Upscale, History, etc.)
├── property_groups/            # Blender PropertyGroups (DreamPrompt, ControlNet, SeamlessResult, TemporalSettings)
├── ui/                         # Sidebar panels across spaces (Image, Shader, 3D View, Render) & Presets
├── sd_configs/                 # Reference YAML configs for single-file SD 1.5, 2.x, SDXL, and ControlNet
├── builtin_presets/            # Default advanced configuration presets (Preview, Final, Debug)
├── community_backends/         # Example template for external Backend implementations
├── requirements/               # Platform-specific pip requirement lockfiles (CUDA, MPS, ROCm, DirectML)
└── scripts/                    # Developer scripts (dependency zipping, seamless detector training)
```

---

## End-to-End Generation Data Flow

```mermaid
sequenceDiagram
    participant User as Blender User / UI
    participant Op as Operator (DreamTexture)
    participant Prompt as DreamPrompt
    participant Backend as DiffusersBackend
    participant ActorFE as Generator (Frontend)
    participant ActorBE as Generator (__actor__ Subprocess)
    participant Diffusers as PyTorch / Diffusers

    User->>Op: Click "Generate"
    Op->>Prompt: prompt.generate_args(context)
    Prompt-->>Op: GenerationArguments (Task, Model, Prompt, ...)
    Op->>Backend: backend.generate(args, step_callback, callback)
    Backend->>ActorFE: gen.prompt_to_image(**kwargs)
    ActorFE->>ActorBE: Queue Message("prompt_to_image", args)
    ActorFE-->>Backend: Return Future
    Backend->>ActorFE: Attach on_step, on_done, on_exception callbacks

    ActorBE->>Diffusers: load_model() & optimizations.apply()
    ActorBE->>Diffusers: _configure_model_padding() (Seamless Axes)
    opt Temporal Stability Enabled
        ActorBE->>ActorBE: prepare_temporal_run() (build_flow, 2x noise advection, CrossFrameAttn)
    end
    loop Every Diffusion Step
        Diffusers-->>ActorBE: callback_on_step_end(latents)
        opt Latent Anchor Active
            ActorBE->>ActorBE: temporal_ctx.on_step_end() (warp & anchor latents)
        end
        ActorBE-->>ActorFE: Queue step GenerationResult
        ActorFE->>Op: Marshal on_step to Blender main thread (bpy.app.timers)
        Op->>User: Update progress bar & preview bpy.types.Image
    end
    Diffusers-->>ActorBE: Final decoded image (NDArray)
    opt Temporal Stability Enabled
        ActorBE->>ActorBE: temporal_ctx.finalize() (bilateral stabilize & commit session)
    end
    ActorBE-->>ActorFE: Queue final GenerationResult & Message.END
    ActorFE->>Op: Marshal on_done to Blender main thread
    Op->>User: Create final Image datablock, ShaderNodeTexImage, and History entry
```
