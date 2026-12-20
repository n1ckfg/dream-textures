from __future__ import annotations

from contextlib import contextmanager
import math
import sys

import numpy as np
try:  # The Blender frontend imports this module (via generator_process); ML deps live only in the actor.
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - frontend process
    torch = None  # type: ignore
    F = None  # type: ignore

RAFT_MAX_SIDE = 640
LK_MAX_SIDE = 1024
MAX_CROSS_FRAME_SEQ_LEN = 4096

_RAFT = None


def _raft():
    """torchvision raft_small, kept on CPU between calls so it doesn't pin VRAM."""
    global _RAFT
    if _RAFT is None:
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
        _RAFT = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
    return _RAFT


def _base_grid(height: int, width: int, device):
    ys = torch.arange(height, device=device, dtype=torch.float32)
    xs = torch.arange(width, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x, grid_y])[None]


def _in_bounds(flow: torch.Tensor) -> torch.Tensor:
    """1 where the flow source lies inside the frame (including edge pixel half-pixel borders)."""
    h, w = flow.shape[-2:]
    coords = _base_grid(h, w, flow.device) + flow
    return (
        (coords[:, 0:1] >= -0.5)
        & (coords[:, 0:1] <= w - 0.5)
        & (coords[:, 1:2] >= -0.5)
        & (coords[:, 1:2] <= h - 0.5)
    ).float()


def warp_image(src: torch.Tensor, bwd_flow: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    """Warp src (N, C, H, W) with backward flow (N, 2, H, W) in pixel units."""
    orig_dtype = src.dtype
    orig_device = src.device
    src_f32 = src.float()
    flow_f32 = bwd_flow.to(device=orig_device, dtype=torch.float32)
    if flow_f32.shape[0] == 1 and src_f32.shape[0] > 1:
        # A single per-frame flow applies to every image/latent in the batch.
        flow_f32 = flow_f32.expand(src_f32.shape[0], -1, -1, -1)

    h, w = src_f32.shape[-2:]
    coords = _base_grid(h, w, orig_device) + flow_f32
    grid = torch.stack(
        [
            coords[:, 0] * (2.0 / max(w - 1, 1)) - 1.0,
            coords[:, 1] * (2.0 / max(h - 1, 1)) - 1.0,
        ],
        dim=-1,
    )
    try:
        warped = F.grid_sample(src_f32, grid, mode=mode, padding_mode="border", align_corners=True)
    except (NotImplementedError, RuntimeError):
        # MPS may lack bicubic grid_sample in some configurations; run on CPU safely.
        warped = F.grid_sample(
            src_f32.cpu(), grid.cpu(), mode=mode, padding_mode="border", align_corners=True
        ).to(orig_device)

    if mode == "bicubic":
        warped = warped.clamp(src_f32.amin(dim=(-2, -1), keepdim=True), src_f32.amax(dim=(-2, -1), keepdim=True))
    return warped.to(orig_dtype)


def _blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = math.ceil(3 * sigma)
    k = torch.exp(-(torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype) / sigma) ** 2 / 2)
    k = (k / k.sum()).expand(x.shape[1], 1, -1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k.unsqueeze(2), groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k.unsqueeze(3), groups=x.shape[1])


def variance_preserving_anchor(
    cur: torch.Tensor, warped_prev: torch.Tensor, factor: torch.Tensor | float, sigma: float = 1.0
) -> torch.Tensor:
    """Blend latents toward a warped reference without draining high-frequency energy.

    A plain lerp between partially decorrelated latents (further low-passed by sub-pixel warping)
    loses variance, so the scheduler sees a latent that is less noisy than its timestep implies and
    the denoiser under-generates detail. Here the low band (structure / color) is blended directly,
    and the high band is blended then rescaled to the current latent's local energy.
    """
    lo_c = _blur2d(cur, sigma)
    lo_p = _blur2d(warped_prev, sigma)
    hi_c = cur - lo_c
    hi = hi_c.lerp(warped_prev - lo_p, factor)
    gain = (_blur2d(hi_c.square(), 2.0).clamp_min(1e-6) / _blur2d(hi.square(), 2.0).clamp_min(1e-6)).sqrt()
    return lo_c.lerp(lo_p, factor) + hi * gain


def _visibility(bwd: torch.Tensor, fwd: torch.Tensor) -> torch.Tensor:
    """Soft forward-backward consistency mask (Sundaram et al., relaxed): 1 where visible in prev frame."""
    warped_fwd = warp_image(fwd, bwd)
    err = (bwd + warped_fwd).square().sum(dim=1, keepdim=True).sqrt()
    thresh = (0.01 * (bwd.square().sum(dim=1, keepdim=True) + warped_fwd.square().sum(dim=1, keepdim=True)) + 0.5).sqrt()
    conf = ((thresh * 1.5 - err) / (thresh * 0.75).clamp(min=0.25)).clamp(0.0, 1.0)
    return _blur2d(conf * _in_bounds(bwd), 1.0).clamp(0.0, 1.0)


def _lk_flow(src: torch.Tensor, dst: torch.Tensor, levels: int = 4, iters: int = 5) -> torch.Tensor:
    """Pure-PyTorch coarse-to-fine Lucas-Kanade flow (1, 2, H, W) from grayscale src to dst."""
    pyr_src = [src]
    pyr_dst = [dst]
    for _ in range(levels - 1):
        if min(pyr_src[-1].shape[-2:]) < 16:
            break
        pyr_src.append(F.avg_pool2d(pyr_src[-1], 2))
        pyr_dst.append(F.avg_pool2d(pyr_dst[-1], 2))

    flow = torch.zeros(1, 2, *pyr_src[-1].shape[-2:], device=src.device, dtype=torch.float32)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=src.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)

    for s, d in zip(reversed(pyr_src), reversed(pyr_dst)):
        lh, lw = s.shape[-2:]
        if flow.shape[-2:] != (lh, lw):
            sh, sw = lh / flow.shape[-2], lw / flow.shape[-1]
            flow = F.interpolate(flow, size=(lh, lw), mode="bilinear", align_corners=False)
            flow[:, 0] *= sw
            flow[:, 1] *= sh
        ix_s = F.conv2d(F.pad(s, (1, 1, 1, 1), mode="replicate"), kx)
        iy_s = F.conv2d(F.pad(s, (1, 1, 1, 1), mode="replicate"), ky)
        for _ in range(iters):
            warped_d = warp_image(d, flow)
            it = warped_d - s
            ix = 0.5 * (ix_s + F.conv2d(F.pad(warped_d, (1, 1, 1, 1), mode="replicate"), kx))
            iy = 0.5 * (iy_s + F.conv2d(F.pad(warped_d, (1, 1, 1, 1), mode="replicate"), ky))
            ixx = _blur2d(ix * ix, 2.0) + 1e-4
            iyy = _blur2d(iy * iy, 2.0) + 1e-4
            ixy = _blur2d(ix * iy, 2.0)
            ixt = _blur2d(ix * it, 2.0)
            iyt = _blur2d(iy * it, 2.0)
            det = (ixx * iyy - ixy * ixy).clamp(min=1e-8)
            du = -(iyy * ixt - ixy * iyt) / det
            dv = -(ixx * iyt - ixy * ixt) / det
            flow = flow + torch.cat([du, dv], dim=1).clamp(-4.0, 4.0)
    return flow


def _estimation_size(h: int, w: int, max_side: int, multiple: int) -> tuple[int, int]:
    scale = min(1.0, max_side / max(h, w))
    return (
        max(multiple * 16, round(h * scale / multiple) * multiple),
        max(multiple * 16, round(w * scale / multiple) * multiple),
    )


def _raft_pair(prev_frame: torch.Tensor, cur_frame: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    model = _raft().to(device)
    try:
        with torch.no_grad():
            p = prev_frame.to(device)
            c = cur_frame.to(device)
            flows = model(torch.cat([c, p]), torch.cat([p, c]))[-1]
            return flows[0:1].cpu(), flows[1:2].cpu()
    finally:
        model.to("cpu")


def _lk_pair(prev_frame: torch.Tensor, cur_frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    prev_gray = (0.299 * prev_frame[:, 0:1] + 0.587 * prev_frame[:, 1:2] + 0.114 * prev_frame[:, 2:3]).cpu()
    cur_gray = (0.299 * cur_frame[:, 0:1] + 0.587 * cur_frame[:, 1:2] + 0.114 * cur_frame[:, 2:3]).cpu()
    return _lk_flow(cur_gray, prev_gray), _lk_flow(prev_gray, cur_gray)


def compute_optical_flow(prev_img: torch.Tensor, cur_img: torch.Tensor, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Compute backward flow (1, 2, h, w) and visibility (1, 1, h, w) on CPU from (1, 3, H, W) in [-1, 1]."""
    h, w = cur_img.shape[-2:]
    use_raft = True
    try:
        _raft()
    except OSError:
        use_raft = False

    if use_raft:
        fh, fw = _estimation_size(h, w, RAFT_MAX_SIDE, 8)
        p = F.interpolate(prev_img, size=(fh, fw), mode="bilinear", antialias=True, align_corners=False) if (fh, fw) != (h, w) else prev_img
        c = F.interpolate(cur_img, size=(fh, fw), mode="bilinear", antialias=True, align_corners=False) if (fh, fw) != (h, w) else cur_img
        try:
            bwd, fwd = _raft_pair(p, c, device)
        except (RuntimeError, NotImplementedError):
            try:
                bwd, fwd = _raft_pair(p, c, "cpu")
            except (OSError, RuntimeError, NotImplementedError):
                use_raft = False

    if not use_raft:
        fh, fw = _estimation_size(h, w, LK_MAX_SIDE, 2)
        p = F.interpolate(prev_img, size=(fh, fw), mode="bilinear", antialias=True, align_corners=False) if (fh, fw) != (h, w) else prev_img
        c = F.interpolate(cur_img, size=(fh, fw), mode="bilinear", antialias=True, align_corners=False) if (fh, fw) != (h, w) else cur_img
        bwd, fwd = _lk_pair(p, c)

    vis = _visibility(bwd, fwd)
    bwd[:, 0] *= w / fw
    bwd[:, 1] *= h / fh
    return bwd, vis


class Flow:
    """Resolution-independent backward optical flow and occlusion visibility mask."""

    def __init__(self, bwd: torch.Tensor, visible: torch.Tensor, size: tuple[int, int], first: bool):
        self.bwd = bwd.cpu().float()
        self.visible = visible.cpu().float()
        self.size = size
        self.first = first

    def at(self, size: tuple[int, int], device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (flow, visibility) resized to (H_t, W_t) on `device`."""
        flow = F.interpolate(self.bwd, size=size, mode="bilinear", antialias=True, align_corners=False)
        flow[:, 0] *= size[1] / max(self.size[1], 1)
        flow[:, 1] *= size[0] / max(self.size[0], 1)
        visible = F.interpolate(self.visible, size=size, mode="bilinear", antialias=True, align_corners=False).clamp_(0.0, 1.0)
        flow = flow.to(device)
        return flow, visible.to(device) * _in_bounds(flow)


def _to_nchw_flow_source(arr: np.ndarray | None) -> torch.Tensor | None:
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    elif a.ndim == 3 and a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    elif a.ndim == 3 and a.shape[-1] > 3:
        a = a[..., :3]
    t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).unsqueeze(0)
    return t * 2.0 - 1.0


def _parse_motion_vectors(motion_vectors, motion_visibility):
    mv = np.asarray(motion_vectors, dtype=np.float32)
    h, w = mv.shape[:2]
    bwd = torch.from_numpy(np.ascontiguousarray(mv[..., :2])).permute(2, 0, 1).unsqueeze(0)
    if mv.shape[-1] >= 3:
        mesh_mask = torch.from_numpy(np.ascontiguousarray(mv[..., 2:3])).permute(2, 0, 1).unsqueeze(0).clamp(0.0, 1.0)
    else:
        mesh_mask = torch.ones((1, 1, h, w), dtype=torch.float32)
    if motion_visibility is not None:
        vis_np = np.asarray(motion_visibility, dtype=np.float32)
        if vis_np.ndim == 3:
            vis_np = vis_np[..., 0]
        vis = torch.from_numpy(np.ascontiguousarray(vis_np)).unsqueeze(0).unsqueeze(0).clamp(0.0, 1.0)
    else:
        vis = _in_bounds(bwd)
    return bwd, vis, mesh_mask, (h, w)


def build_flow(
    motion_source: str,
    prev_src: np.ndarray | None,
    cur_src: np.ndarray | None,
    motion_vectors: np.ndarray | None,
    motion_visibility: np.ndarray | None,
    target_size: tuple[int, int],
    device,
) -> Flow:
    """Construct a `Flow` object for the current frame from 3D motion vectors, optical flow, or hybrid."""
    has_mv = motion_vectors is not None
    has_imgs = prev_src is not None and cur_src is not None

    mode = motion_source
    if mode == "auto":
        if has_mv and has_imgs:
            mode = "hybrid"
        elif has_mv:
            mode = "motion_vectors"
        elif has_imgs:
            mode = "optical_flow"
        else:
            return Flow(torch.zeros(1, 2, 1, 1), torch.zeros(1, 1, 1, 1), target_size, first=False)

    if mode == "motion_vectors":
        if not has_mv:
            return Flow(torch.zeros(1, 2, 1, 1), torch.zeros(1, 1, 1, 1), target_size, first=False)
        bwd_3d, vis_3d, _, mv_size = _parse_motion_vectors(motion_vectors, motion_visibility)
        return Flow(bwd_3d, vis_3d * _in_bounds(bwd_3d), mv_size, first=False)

    if mode == "optical_flow":
        if not has_imgs:
            return Flow(torch.zeros(1, 2, 1, 1), torch.zeros(1, 1, 1, 1), target_size, first=False)
        prev_t = _to_nchw_flow_source(prev_src)
        cur_t = _to_nchw_flow_source(cur_src)
        if prev_t.shape[-2:] != target_size:
            prev_t = F.interpolate(prev_t, size=target_size, mode="bilinear", antialias=True, align_corners=False)
        if cur_t.shape[-2:] != target_size:
            cur_t = F.interpolate(cur_t, size=target_size, mode="bilinear", antialias=True, align_corners=False)
        bwd_opt, vis_opt = compute_optical_flow(prev_t, cur_t, device)
        return Flow(bwd_opt, vis_opt, target_size, first=False)

    # Hybrid (3D + Optical Flow)
    if not has_mv:
        return build_flow("optical_flow", prev_src, cur_src, None, None, target_size, device)
    if not has_imgs:
        return build_flow("motion_vectors", None, None, motion_vectors, motion_visibility, target_size, device)

    prev_t = _to_nchw_flow_source(prev_src)
    cur_t = _to_nchw_flow_source(cur_src)
    if prev_t.shape[-2:] != target_size:
        prev_t = F.interpolate(prev_t, size=target_size, mode="bilinear", antialias=True, align_corners=False)
    if cur_t.shape[-2:] != target_size:
        cur_t = F.interpolate(cur_t, size=target_size, mode="bilinear", antialias=True, align_corners=False)

    bwd_opt, vis_opt = compute_optical_flow(prev_t, cur_t, device)
    hc, wc = bwd_opt.shape[-2:]
    ht, wt = target_size

    # Scale optical flow from target_size pixel units to common (hc, wc) pixel units
    bwd_opt_c = bwd_opt.clone()
    bwd_opt_c[:, 0] *= wc / max(wt, 1)
    bwd_opt_c[:, 1] *= hc / max(ht, 1)

    bwd_3d, vis_3d, mesh_mask, mv_size = _parse_motion_vectors(motion_vectors, motion_visibility)
    h3, w3 = mv_size
    bwd_3d_c = F.interpolate(bwd_3d, size=(hc, wc), mode="bilinear", antialias=True, align_corners=False)
    bwd_3d_c[:, 0] *= wc / max(w3, 1)
    bwd_3d_c[:, 1] *= hc / max(h3, 1)
    vis_3d_c = F.interpolate(vis_3d, size=(hc, wc), mode="bilinear", antialias=True, align_corners=False).clamp_(0.0, 1.0)
    mask_c = F.interpolate(mesh_mask, size=(hc, wc), mode="bilinear", antialias=True, align_corners=False).clamp_(0.0, 1.0)

    prev_c = F.interpolate(prev_t, size=(hc, wc), mode="bilinear", antialias=True, align_corners=False) if prev_t.shape[-2:] != (hc, wc) else prev_t
    cur_c = F.interpolate(cur_t, size=(hc, wc), mode="bilinear", antialias=True, align_corners=False) if cur_t.shape[-2:] != (hc, wc) else cur_t

    # Compare photometric consistency in [0, 1] scale (tensors are in [-1, 1], so divide abs diff by 2)
    err_3d = (cur_c - warp_image(prev_c, bwd_3d_c, mode="bilinear")).abs().mean(dim=1, keepdim=True) * 0.5
    err_opt = (cur_c - warp_image(prev_c, bwd_opt_c, mode="bilinear")).abs().mean(dim=1, keepdim=True) * 0.5

    use_3d = ((mask_c > 0.5) & (err_3d <= err_opt + 0.03)).float()
    use_3d = _blur2d(use_3d, 1.0).clamp(0.0, 1.0)

    bwd = bwd_3d_c * use_3d + bwd_opt_c * (1.0 - use_3d)
    vis = (vis_3d_c * use_3d + vis_opt * (1.0 - use_3d)) * _in_bounds(bwd)
    return Flow(bwd, vis.clamp(0.0, 1.0), (hc, wc), first=False)


def advance_noise(fine, rem_x, rem_y, flow, visible, generator):
    """Advect a 2x sub-pixel Gaussian noise grid (1, C, 2h, 2w) one frame along backward flow."""
    _, channels, fh, fw = fine.shape
    n_fine = fh * fw
    xs = torch.arange(fw, dtype=torch.float32)
    ys = torch.arange(fh, dtype=torch.float32)[:, None]
    flow = flow[0].clone()
    approx_src = (
        (ys + flow[1]).round().long().clamp(0, fh - 1) * fw
        + (xs + flow[0]).round().long().clamp(0, fw - 1)
    ).flatten()
    total_dx = flow[0] + rem_x.flatten()[approx_src].view(fh, fw)
    total_dy = flow[1] + rem_y.flatten()[approx_src].view(fh, fw)
    step_dx = total_dx.round()
    step_dy = total_dy.round()
    sx = step_dx + xs
    sy = step_dy + ys
    valid = (visible[0, 0] > 0.5) & (sx >= 0) & (sx < fw) & (sy >= 0) & (sy < fh)
    src = (sy.long().clamp(0, fh - 1) * fw + sx.long().clamp(0, fw - 1)).flatten()

    pos = torch.arange(n_fine, dtype=torch.int32)
    owner = torch.full((n_fine,), -1, dtype=torch.int32)
    owner.scatter_reduce_(0, src, torch.where(valid.flatten(), pos, -1), reduce="amax")
    keep = owner[src] == pos
    fresh = torch.randn(1, channels, n_fine, generator=generator)
    fine = torch.where(keep, fine.flatten(2)[:, :, src], fresh).view(1, channels, fh, fw)
    keep = keep.view(fh, fw)
    zero = torch.zeros(())
    return fine, torch.where(keep, total_dx - step_dx, zero), torch.where(keep, total_dy - step_dy, zero)


class WarpedNoiseState:
    """Persistent 2x sub-pixel noise advection state across animation frames."""

    def __init__(self):
        self.shape = None
        self.generator = None
        self.fine = None
        self.rem_x = None
        self.rem_y = None

    def next_noise(self, shape: tuple[int, int, int, int], seed: int, flow: Flow, strength: float) -> torch.Tensor:
        b, c, h, w = shape
        chw = (c, h, w)
        restart = flow.first or self.shape != chw or self.fine is None
        if restart:
            self.shape = chw
            self.generator = torch.Generator().manual_seed(int(seed))
            self.fine = torch.randn(1, c, 2 * h, 2 * w, generator=self.generator)
            self.rem_x = torch.zeros(2 * h, 2 * w)
            self.rem_y = torch.zeros(2 * h, 2 * w)
        else:
            f_2x, vis_2x = flow.at((2 * h, 2 * w), "cpu")
            self.fine, self.rem_x, self.rem_y = advance_noise(
                self.fine, self.rem_x, self.rem_y, f_2x, vis_2x, self.generator
            )

        noise = F.avg_pool2d(self.fine, 2) * 2.0
        if strength < 1.0:
            fresh = torch.randn(1, c, h, w, generator=self.generator)
            noise = math.sqrt(strength) * noise + math.sqrt(1.0 - strength) * fresh
        if b > 1:
            extra = torch.randn(b - 1, c, h, w, generator=self.generator)
            noise = torch.cat([noise, extra], dim=0)
        return noise


class CrossFrameAttnProcessor:
    """UNet self-attention processor attending to cached K,V from first and/or previous frames."""

    def __init__(
        self,
        layer_name: str,
        mode: str,
        weight: float,
        is_first: bool,
        frame_index: int,
        first_kv: dict,
        prev_kv: dict,
        next_prev_kv: dict,
        depth_weight: torch.Tensor | None = None,
        latent_grid: tuple[int, int] | None = None,
    ):
        self.layer_name = layer_name
        self.mode = mode
        self.weight = weight
        self.is_first = is_first
        self.frame_index = frame_index
        self.first_kv = first_kv
        self.prev_kv = prev_kv
        self.next_prev_kv = next_prev_kv
        self.depth_weight = depth_weight
        self.latent_grid = latent_grid
        self._token_weight_cache: dict[int, torch.Tensor] = {}
        self._call_idx = 0

    def _token_weights(self, seq_len: int) -> torch.Tensor | None:
        """Per-token depth weight (1, 1, seq_len, 1) for a latent grid matching `seq_len`, or None."""
        if self.depth_weight is None or self.latent_grid is None or seq_len <= 0:
            return None
        cached = self._token_weight_cache.get(seq_len)
        if cached is not None:
            return cached
        gh, gw = self.latent_grid
        if gh <= 0 or gw <= 0:
            return None
        w = max(1, int(round(math.sqrt(seq_len * gw / gh))))
        if seq_len % w != 0:
            return None
        h = seq_len // w
        if h * w != seq_len:
            return None
        if (h, w) == self.depth_weight.shape[-2:]:
            wt = self.depth_weight.reshape(1, 1, seq_len, 1)
        else:
            wt = F.interpolate(self.depth_weight, size=(h, w), mode="bilinear", align_corners=False)
            wt = wt.reshape(1, 1, seq_len, 1)
        self._token_weight_cache[seq_len] = wt
        return wt

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        is_self_attn = encoder_hidden_states is None
        if is_self_attn:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if is_self_attn and attention_mask is None:
            idx = self._call_idx
            self._call_idx += 1
            seq_len = key.shape[2]
            cache_key = (self.layer_name, idx)

            if seq_len <= MAX_CROSS_FRAME_SEQ_LEN:
                cached = (key.detach().to("cpu", dtype=torch.float16), value.detach().to("cpu", dtype=torch.float16))
                self.next_prev_kv[cache_key] = cached
                if self.is_first:
                    self.first_kv[cache_key] = cached

            if not self.is_first and self.weight > 0.0 and seq_len <= MAX_CROSS_FRAME_SEQ_LEN:
                ref_keys = []
                ref_vals = []
                if self.mode == "first_prev" and cache_key in self.first_kv:
                    fk, fv = self.first_kv[cache_key]
                    if fk.shape[:2] == key.shape[:2] and fk.shape[3] == key.shape[3]:
                        ref_keys.append(fk.to(device=key.device, dtype=key.dtype))
                        ref_vals.append(fv.to(device=value.device, dtype=value.dtype))
                if (self.mode == "prev" or self.frame_index > 1) and cache_key in self.prev_kv:
                    pk, pv = self.prev_kv[cache_key]
                    if pk.shape[:2] == key.shape[:2] and pk.shape[3] == key.shape[3]:
                        ref_keys.append(pk.to(device=key.device, dtype=key.dtype))
                        ref_vals.append(pv.to(device=value.device, dtype=value.dtype))

                if ref_keys:
                    cat_k = torch.cat([*ref_keys, key], dim=2)
                    cat_v = torch.cat([*ref_vals, value], dim=2)
                    out_cf = F.scaled_dot_product_attention(
                        query, cat_k, cat_v, attn_mask=None, dropout_p=0.0, is_causal=False
                    )
                    token_weights = self._token_weights(seq_len)
                    if token_weights is not None:
                        out_self = F.scaled_dot_product_attention(
                            query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
                        )
                        eff = (self.weight * token_weights).to(device=out_self.device, dtype=out_self.dtype)
                        hidden_states = out_self + eff * (out_cf - out_self)
                    elif self.weight < 1.0:
                        out_self = F.scaled_dot_product_attention(
                            query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
                        )
                        hidden_states = out_self.lerp(out_cf, self.weight)
                    else:
                        hidden_states = out_cf
                else:
                    hidden_states = F.scaled_dot_product_attention(
                        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
                    )
            else:
                hidden_states = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
                )
        else:
            hidden_states = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


def _depth_weight_numpy(depth, near_factor: float, far_factor: float) -> np.ndarray | None:
    """Normalized depth (1 = near camera, 0 = far/background) -> (H, W) float32 weights in [min(near, far), max(near, far)], or None if unusable."""
    if depth is None:
        return None
    try:
        d = np.asarray(depth, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if d.ndim == 3:
        if d.shape[-1] == 1:
            d = d[..., 0]
        elif d.shape[0] == 1:
            d = d[0]
        else:
            return None
    if d.ndim != 2 or d.size == 0 or not np.isfinite(d).all():
        return None
    d = np.clip(d, 0.0, 1.0)
    return (near_factor + (far_factor - near_factor) * (1.0 - d)).astype(np.float32)


def stabilize_frame(
    cur_img_np: np.ndarray,
    prev_img_tensor: torch.Tensor | None,
    flow: Flow,
    strength: float,
    sigma: float,
    device,
    depth_weight: torch.Tensor | None = None,
) -> tuple[np.ndarray, torch.Tensor]:
    """Motion-compensated temporal bilateral filter damping shimmer without ghosting edges."""
    arr = np.asarray(cur_img_np, dtype=np.float32)
    cur = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(device)
    h, w = cur.shape[-2:]
    if not flow.first and prev_img_tensor is not None and prev_img_tensor.shape[-2:] == (h, w) and strength > 0.0:
        warp, visible = flow.at((h, w), device)
        warped = warp_image(prev_img_tensor.to(device=device, dtype=torch.float32), warp, mode="bicubic")
        inv_2sigma2 = 1.0 / (2.0 * max(sigma, 1e-4) ** 2)
        range_w = torch.exp(-(cur - warped).square().mean(dim=1, keepdim=True) * inv_2sigma2)
        factor = strength * visible * range_w
        if depth_weight is not None:
            factor = factor * depth_weight
        cur = cur.lerp(warped, factor)
    out_np = cur[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
    return out_np, cur.detach().cpu()


class TemporalSession:
    """Cached previous-frame state for a single render/node session."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_frame = None
        self.frame_index = 0
        self.size = None
        self.model_key = None
        self.last_flow_source = None
        self.noise_state = WarpedNoiseState()
        self.prev_step_latents = {}
        self.first_kv = {}
        self.prev_kv = {}
        self.last_output_image = None


class TemporalRunContext:
    """Per-frame runtime coordinator for noise advection, cross-frame attention, anchoring, and stabilization."""

    def __init__(
        self,
        session: TemporalSession,
        pipe,
        config,
        flow: Flow,
        advected_noise: torch.Tensor | None,
        device,
        steps: int,
        seed: int,
        model_key,
        size: tuple[int, int],
    ):
        self.session = session
        self.pipe = pipe
        self.config = config
        self.flow = flow
        self.advected_noise = advected_noise
        self.device = device
        self.steps = max(int(steps), 1)
        self.seed = seed
        self.model_key = model_key
        self.size = size
        self._step_latents = {}
        self._next_prev_kv = {}
        self._frame_index = 0 if flow.first else session.frame_index + 1
        self._depth_weight_base = None
        self._depth_weight_cache = {}
        if getattr(config, "depth_weighting", False) and getattr(config, "depth", None) is not None:
            self._depth_weight_base = _depth_weight_numpy(
                config.depth, float(config.depth_near_factor), float(config.depth_far_factor)
            )

    def depth_weight_at(self, size, device) -> torch.Tensor | None:
        """Cached (1, 1, h, w) float32 temporal weight map resized to `size`, or None if depth weighting is unavailable."""
        if self._depth_weight_base is None:
            return None
        key = (int(size[0]), int(size[1]), str(device))
        cached = self._depth_weight_cache.get(key)
        if cached is None:
            t = torch.from_numpy(np.ascontiguousarray(self._depth_weight_base)).unsqueeze(0).unsqueeze(0)
            if t.shape[-2:] != key[:2]:
                t = F.interpolate(t, size=key[:2], mode="bilinear", align_corners=False)
            cached = t.to(device=device, dtype=torch.float32)
            self._depth_weight_cache[key] = cached
        return cached

    @contextmanager
    def context(self):
        patched_modules = []
        orig_processors = None

        if self.advected_noise is not None:
            target_shape = tuple(self.advected_noise.shape)
            advected = self.advected_noise
            used = False

            def _make_wrapper(orig_fn):
                def _wrapped_randn(shape, generator=None, device=None, dtype=None, layout=None):
                    nonlocal used
                    if not used and tuple(shape) == target_shape:
                        used = True
                        return advected.to(device=device, dtype=dtype)
                    return orig_fn(shape, generator=generator, device=device, dtype=dtype, layout=layout)
                return _wrapped_randn

            seen_mods = set()
            candidate_mods = []
            for cls in type(self.pipe).__mro__:
                mod = sys.modules.get(cls.__module__)
                if mod is not None and mod not in seen_mods and hasattr(mod, "randn_tensor"):
                    seen_mods.add(mod)
                    candidate_mods.append(mod)
            import diffusers.utils.torch_utils as torch_utils_mod
            if torch_utils_mod not in seen_mods and hasattr(torch_utils_mod, "randn_tensor"):
                seen_mods.add(torch_utils_mod)
                candidate_mods.append(torch_utils_mod)

            for mod in candidate_mods:
                orig_fn = getattr(mod, "randn_tensor")
                setattr(mod, "randn_tensor", _make_wrapper(orig_fn))
                patched_modules.append((mod, orig_fn))

            self.pipe._advected_noise = advected

        if self.config.cross_frame_attention != "off" and self.config.cross_frame_weight > 0.0 and hasattr(self.pipe, "unet"):
            orig_processors = dict(self.pipe.unet.attn_processors)
            new_processors = {}
            attn_depth_weight = None
            attn_latent_grid = None
            if self._depth_weight_base is not None:
                vae_scale = getattr(self.pipe, "vae_scale_factor", 8)
                h_lat = max(1, int(self.size[0]) // int(vae_scale))
                w_lat = max(1, int(self.size[1]) // int(vae_scale))
                attn_depth_weight = self.depth_weight_at((h_lat, w_lat), self.device)
                attn_latent_grid = (h_lat, w_lat)
            for key, proc in orig_processors.items():
                if key.endswith("attn1.processor"):
                    new_processors[key] = CrossFrameAttnProcessor(
                        layer_name=key,
                        mode=self.config.cross_frame_attention,
                        weight=float(self.config.cross_frame_weight),
                        is_first=self.flow.first,
                        frame_index=self._frame_index,
                        first_kv=self.session.first_kv,
                        prev_kv=self.session.prev_kv,
                        next_prev_kv=self._next_prev_kv,
                        depth_weight=attn_depth_weight,
                        latent_grid=attn_latent_grid,
                    )
                else:
                    new_processors[key] = proc
            self.pipe.unet.set_attn_processor(new_processors)

        try:
            yield self
        finally:
            for mod, orig_fn in patched_modules:
                setattr(mod, "randn_tensor", orig_fn)
            if hasattr(self.pipe, "_advected_noise"):
                delattr(self.pipe, "_advected_noise")
            if orig_processors is not None:
                self.pipe.unet.set_attn_processor(orig_processors)

    def on_step_end(self, step: int, callback_kwargs: dict):
        if self.config.latent_anchor <= 0.0:
            return
        # img2img-style pipelines (strength < 1) run a truncated schedule whose step indices restart at 0,
        # so measure progress against the steps actually executed, not the requested count.
        total = getattr(self.pipe, "_num_timesteps", None) or self.steps
        progress = step / max(int(total), 1)
        if progress >= self.config.anchor_end:
            return
        latents = callback_kwargs.get("latents")
        if latents is None:
            return

        if not self.flow.first and step in self.session.prev_step_latents:
            prev_lat = self.session.prev_step_latents[step]
            if prev_lat.shape == latents.shape:
                warp, visible = self.flow.at(latents.shape[-2:], latents.device)
                warped_prev = warp_image(prev_lat.to(device=latents.device, dtype=torch.float32), warp, mode="bicubic")
                alpha = self.config.latent_anchor * 0.5 * (1.0 + math.cos(math.pi * progress / max(self.config.anchor_end, 1e-4)))
                factor = alpha * visible.float()
                depth_w = self.depth_weight_at(latents.shape[-2:], latents.device)
                if depth_w is not None:
                    factor = factor * depth_w
                latents = variance_preserving_anchor(latents.float(), warped_prev, factor).to(dtype=latents.dtype)
                callback_kwargs["latents"] = latents

        self._step_latents[step] = latents.detach().cpu()

    def finalize(self, images):
        if isinstance(images, np.ndarray):
            was_3d = images.ndim == 3
            batch = images[None] if was_3d else images
            out_0, next_prev_img = stabilize_frame(
                batch[0],
                self.session.last_output_image,
                self.flow,
                float(self.config.stabilize_strength),
                float(self.config.stabilize_sigma),
                self.device,
                depth_weight=self.depth_weight_at(batch.shape[1:3], self.device),
            )
            if batch.shape[0] > 1:
                out = batch.copy()
                out[0] = out_0
            else:
                out = out_0 if was_3d else out_0[None]
        elif isinstance(images, list) and len(images) > 0:
            out_0, next_prev_img = stabilize_frame(
                images[0],
                self.session.last_output_image,
                self.flow,
                float(self.config.stabilize_strength),
                float(self.config.stabilize_sigma),
                self.device,
                depth_weight=self.depth_weight_at(np.asarray(images[0]).shape[:2], self.device),
            )
            out = [out_0, *images[1:]]
        else:
            out = images
            next_prev_img = self.session.last_output_image

        self.session.last_frame = self.config.frame
        self.session.frame_index = self._frame_index
        self.session.size = self.size
        self.session.model_key = self.model_key
        if self.config.flow_source is not None:
            self.session.last_flow_source = np.asarray(self.config.flow_source, dtype=np.float32).copy()
        else:
            self.session.last_flow_source = None
        self.session.prev_step_latents = self._step_latents
        self.session.prev_kv = self._next_prev_kv
        self.session.last_output_image = next_prev_img
        return out


def prepare_temporal_run(
    actor,
    pipe,
    config,
    *,
    device,
    dtype,
    width: int,
    height: int,
    seed: int | None,
    steps: int,
    model_key,
    batch_size: int = 1,
) -> TemporalRunContext | None:
    """Initialize or advance a `TemporalSession` and return a `TemporalRunContext`, or `None` if disabled."""
    if config is None or not config.enabled:
        return None

    sessions = getattr(actor, "_temporal_sessions", None)
    if sessions is None:
        sessions = {}
        setattr(actor, "_temporal_sessions", sessions)

    session = sessions.get(config.session_id)
    if session is None:
        session = TemporalSession()
        sessions[config.session_id] = session

    target_size = (int(height), int(width))
    step_delta = config.frame_step if config.frame_step != 0 else 1
    is_first = (
        config.reset
        or config.frame == config.frame_start
        or session.last_frame is None
        or config.frame != session.last_frame + step_delta
        or session.size != target_size
        or session.model_key != model_key
    )

    if is_first:
        session.reset()
        flow = Flow(torch.zeros(1, 2, 1, 1), torch.zeros(1, 1, 1, 1), target_size, first=True)
    else:
        flow = build_flow(
            config.motion_source,
            session.last_flow_source,
            config.flow_source,
            config.motion_vectors,
            config.motion_visibility,
            target_size,
            device,
        )

    effective_seed = 0 if seed is None else int(seed)
    advected_noise = None
    if config.noise_advection > 0.0 and hasattr(pipe, "vae"):
        vae_scale = getattr(pipe, "vae_scale_factor", 8)
        latent_channels = getattr(pipe.vae.config, "latent_channels", 4)
        latent_shape = (int(batch_size), int(latent_channels), int(height) // vae_scale, int(width) // vae_scale)
        advected_noise = session.noise_state.next_noise(
            latent_shape, effective_seed, flow, float(config.noise_advection)
        )

    return TemporalRunContext(
        session=session,
        pipe=pipe,
        config=config,
        flow=flow,
        advected_noise=advected_noise,
        device=device,
        steps=steps,
        seed=effective_seed,
        model_key=model_key,
        size=target_size,
    )
