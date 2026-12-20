from dataclasses import dataclass
from typing import Any


@dataclass
class TemporalConfig:
    """Configuration and per-frame motion inputs for temporal stability across animation frames."""

    enabled: bool = False
    session_id: str = "default"
    frame: int = 0
    frame_start: int = 1
    frame_step: int = 1
    reset: bool = False
    motion_source: str = "auto"  # "auto" | "optical_flow" | "motion_vectors" | "hybrid"
    noise_advection: float = 1.0
    latent_anchor: float = 0.5
    anchor_end: float = 0.75
    cross_frame_attention: str = "first_prev"  # "off" | "prev" | "first_prev"
    cross_frame_weight: float = 1.0
    stabilize_strength: float = 0.35
    stabilize_sigma: float = 0.04
    # Optional per-frame numpy arrays (top-to-bottom):
    # - flow_source: (H, W, 3) float32 in [0, 1] (e.g. Viewport Color / Cycles Combined / Depth RGB)
    # - motion_vectors: (H, W, 2) or (H, W, 3) float32 backward pixel flow (dx, dy[, mesh_mask])
    # - motion_visibility: (H, W) float32 in [0, 1] optional 3D disocclusion mask
    flow_source: Any = None
    motion_vectors: Any = None
    motion_visibility: Any = None
    depth: Any = None            # optional (H, W) float32 numpy depth map, 1 = near camera, 0 = far/background
    depth_weighting: bool = False
    depth_near_factor: float = 0.25   # temporal effect multiplier at the nearest depth
    depth_far_factor: float = 1.0     # temporal effect multiplier at the farthest depth
