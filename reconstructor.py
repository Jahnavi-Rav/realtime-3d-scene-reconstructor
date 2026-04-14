"""
Real-time 3D Scene Reconstructor
SLAM + NeRF based real-time 3D reconstruction from monocular video.
Author: Jahnavi Ravi
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def to_matrix(self) -> np.ndarray:
        K = np.eye(3)
        K[0, 0], K[1, 1] = self.fx, self.fy
        K[0, 2], K[1, 2] = self.cx, self.cy
        return K


@dataclass
class Keyframe:
    frame_id: int
    timestamp: float
    image: torch.Tensor          # (H, W, 3)
    depth: Optional[torch.Tensor]  # (H, W)
    pose: torch.Tensor           # (4, 4) SE3 transform
    features: Optional[torch.Tensor] = None


class PositionalEncoding(nn.Module):
    """Fourier positional encoding for NeRF."""
    def __init__(self, num_freqs: int = 10, include_input: bool = True):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        freqs = 2.0 ** torch.linspace(0.0, num_freqs - 1, num_freqs)
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = [x] if self.include_input else []
        for freq in self.freqs:
            out.append(torch.sin(freq * x))
            out.append(torch.cos(freq * x))
        return torch.cat(out, dim=-1)

    @property
    def output_dim(self) -> int:
        base = 3 if self.include_input else 0
        return base + 2 * self.num_freqs * 3


class NeRFNetwork(nn.Module):
    """Compact NeRF MLP for real-time scene representation."""
    def __init__(self, pos_freqs: int = 10, dir_freqs: int = 4, hidden_dim: int = 256, num_layers: int = 8):
        super().__init__()
        self.pos_enc = PositionalEncoding(pos_freqs)
        self.dir_enc = PositionalEncoding(dir_freqs)
        pos_dim = self.pos_enc.output_dim
        dir_dim = self.dir_enc.output_dim

        layers = []
        in_dim = pos_dim
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if i == 4:  # skip connection at layer 5
                in_dim = hidden_dim + pos_dim
            else:
                in_dim = hidden_dim
        self.backbone = nn.ModuleList(layers)
        self.sigma_head = nn.Linear(hidden_dim, 1)  # density
        self.feat_head = nn.Linear(hidden_dim, hidden_dim)
        self.color_head = nn.Sequential(
            nn.Linear(hidden_dim + dir_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid()
        )

    def forward(self, positions: torch.Tensor, directions: torch.Tensor):
        pos_enc = self.pos_enc(positions)    # (N, pos_dim)
        dir_enc = self.dir_enc(directions)   # (N, dir_dim)

        h = pos_enc
        skip_idx = 4
        for i, layer in enumerate(self.backbone):
            if i == skip_idx * 2:  # account for ReLU layers
                h = torch.cat([h, pos_enc], dim=-1)
            h = layer(h)

        sigma = F.relu(self.sigma_head(h))   # (N, 1)
        feat = self.feat_head(h)             # (N, hidden_dim)
        color = self.color_head(torch.cat([feat, dir_enc], dim=-1))  # (N, 3)
        return sigma, color


class VolumeRenderer:
    """Differentiable volume renderer for NeRF."""
    @staticmethod
    def render_rays(
        model: NeRFNetwork,
        ray_origins: torch.Tensor,
        ray_dirs: torch.Tensor,
        near: float = 0.1,
        far: float = 10.0,
        num_samples: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = ray_origins.shape[0]
        t_vals = torch.linspace(near, far, num_samples, device=ray_origins.device)
        t_vals = t_vals.expand(N, num_samples)

        # Stratified sampling
        mids = 0.5 * (t_vals[..., 1:] + t_vals[..., :-1])
        upper = torch.cat([mids, t_vals[..., -1:]], dim=-1)
        lower = torch.cat([t_vals[..., :1], mids], dim=-1)
        t_rand = torch.rand_like(t_vals)
        t_vals = lower + (upper - lower) * t_rand

        # Sample 3D points
        pts = ray_origins[..., None, :] + ray_dirs[..., None, :] * t_vals[..., :, None]  # (N, S, 3)
        dirs = ray_dirs[:, None].expand_as(pts)

        pts_flat = pts.reshape(-1, 3)
        dirs_flat = dirs.reshape(-1, 3)
        sigma, color = model(pts_flat, dirs_flat)
        sigma = sigma.reshape(N, num_samples)
        color = color.reshape(N, num_samples, 3)

        # Volume rendering integral
        deltas = torch.cat([
            t_vals[..., 1:] - t_vals[..., :-1],
            torch.full((N, 1), 1e10, device=t_vals.device)
        ], dim=-1)
        alpha = 1.0 - torch.exp(-sigma * deltas)
        T = torch.cumprod(torch.cat([torch.ones((N, 1), device=alpha.device), 1.0 - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
        weights = alpha * T

        rgb = (weights[..., None] * color).sum(dim=1)
        depth = (weights * t_vals).sum(dim=1)
        acc = weights.sum(dim=1)
        return rgb, depth, acc


class SLAMTracker:
    """Lightweight pose tracker using feature matching."""
    def __init__(self, intrinsics: CameraIntrinsics):
        self.intrinsics = intrinsics
        self.keyframes: List[Keyframe] = []
        self.current_pose = torch.eye(4)

    def track(self, frame: torch.Tensor, timestamp: float) -> torch.Tensor:
        """Estimate camera pose for the current frame."""
        # TODO: Replace with real feature-based tracking (ORB-SLAM style)
        # For now returns identity (will be updated with optical flow)
        frame_id = len(self.keyframes)
        kf = Keyframe(
            frame_id=frame_id,
            timestamp=timestamp,
            image=frame,
            depth=None,
            pose=self.current_pose.clone()
        )
        if frame_id % 10 == 0:  # Insert keyframe every 10 frames
            self.keyframes.append(kf)
            logger.debug(f"New keyframe #{frame_id} at t={timestamp:.3f}s")
        return self.current_pose


class RealtimeReconstructor:
    """Main real-time 3D reconstruction pipeline."""
    def __init__(self, intrinsics: CameraIntrinsics, device: str = "cuda"):
        self.intrinsics = intrinsics
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.nerf = NeRFNetwork().to(self.device)
        self.slam = SLAMTracker(intrinsics)
        self.renderer = VolumeRenderer()
        self.optimizer = torch.optim.Adam(self.nerf.parameters(), lr=5e-4)
        self.frame_count = 0
        logger.info(f"RealtimeReconstructor initialized on {self.device}")

    def process_frame(self, frame: np.ndarray) -> dict:
        """Process a single RGB frame and update the 3D scene model."""
        t0 = time.perf_counter()
        self.frame_count += 1
        timestamp = time.time()

        frame_tensor = torch.from_numpy(frame).float().to(self.device) / 255.0
        pose = self.slam.track(frame_tensor, timestamp)

        # Sample rays and optimize NeRF
        ray_origins, ray_dirs = self._generate_rays(pose)
        self.optimizer.zero_grad()
        rgb, depth, acc = self.renderer.render_rays(
            self.nerf, ray_origins, ray_dirs, num_samples=64
        )

        # Photometric loss against ground-truth pixels
        H, W = frame_tensor.shape[:2]
        gt_pixels = frame_tensor.reshape(-1, 3)[:ray_origins.shape[0]]
        loss = F.mse_loss(rgb, gt_pixels)
        loss.backward()
        self.optimizer.step()

        fps = 1.0 / (time.perf_counter() - t0)
        return {"frame_id": self.frame_count, "loss": loss.item(), "fps": fps, "depth_mean": depth.mean().item()}

    def _generate_rays(self, pose: torch.Tensor, num_rays: int = 1024):
        """Generate random camera rays from the current pose."""
        K = self.intrinsics
        us = torch.randint(0, K.width, (num_rays,), device=self.device).float()
        vs = torch.randint(0, K.height, (num_rays,), device=self.device).float()
        dirs_cam = torch.stack([
            (us - K.cx) / K.fx,
            (vs - K.cy) / K.fy,
            torch.ones(num_rays, device=self.device)
        ], dim=-1)
        R = pose[:3, :3].to(self.device)
        t = pose[:3, 3].to(self.device)
        dirs_world = (R @ dirs_cam.T).T
        origins = t.expand(num_rays, -1)
        return origins, F.normalize(dirs_world, dim=-1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    intrinsics = CameraIntrinsics(fx=525.0, fy=525.0, cx=320.0, cy=240.0, width=640, height=480)
    reconstructor = RealtimeReconstructor(intrinsics, device="cuda")
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    for i in range(5):
        result = reconstructor.process_frame(dummy_frame)
        print(f"Frame {result['frame_id']}: loss={result['loss']:.4f}, fps={result['fps']:.1f}")
