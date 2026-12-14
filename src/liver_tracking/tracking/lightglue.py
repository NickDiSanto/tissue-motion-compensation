"""Optional pretrained ALIKED and LightGlue feature matching."""

from __future__ import annotations
import os
import time
from dataclasses import dataclass
import cv2
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from liver_tracking.tracking.learned import LearnedConfig

# Checkpoint names as cached by LightGlue, with their upstream sources.
WEIGHTS = {"aliked-n16.pth": "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth",
           "aliked_lightglue_v0-1_arxiv.pth": "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth"}


def checkpoint_dir() -> str:
    """Where torch.hub looks for cached weights: $TORCH_HOME/hub/checkpoints (torch's own rule)."""
    home = os.environ.get("TORCH_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "torch")
    return os.path.join(os.path.expanduser(home), "hub", "checkpoints")


def missing_weights() -> list[str]:
    d = checkpoint_dir()
    return [f for f in WEIGHTS if not os.path.isfile(os.path.join(d, f)) or os.path.getsize(os.path.join(d, f)) == 0]


def inside_feature_mask(uv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, mask.shape[1] - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[v, u] > 0


@dataclass
class Matches:
    uv_view: np.ndarray             # (n, 2) pixels in the reference image
    uv_cur: np.ndarray              # (n, 2) pixels in the current image
    seconds: float                  # current-image work (reference features are cached)
    view_id: np.ndarray             # (n,) index of the reference feature


@dataclass(frozen=True)
class _FeatureView:
    """Masked LightGlue inputs on the model device and their (N, 2) CPU pixels."""

    tensors: dict
    keypoints: np.ndarray


class AlikedLightGlue:
    """ALIKED keypoints + LightGlue (github.com/cvg/LightGlue; ALIKED BSD-3, LightGlue Apache-2.0).
    Weights must already be in ``$TORCH_HOME/hub/checkpoints`` (``allow_download`` False: never
    fetched here; see docs/installation.md for the local model files)."""

    name = "aliked+lightglue"

    def __init__(self, max_keypoints: int = 2048, device: str = "cuda", allow_download: bool = False,
                 detection_threshold: float = 0.2):
        import importlib.util
        import sys
        for mod in ("torch", "lightglue"):              # the most likely mistake first: the wrong Python
            if importlib.util.find_spec(mod) is None:
                raise ModuleNotFoundError(f"no module {mod!r} in {sys.executable} (use an interpreter with both learned dependencies)")
        miss = missing_weights()
        if miss and not allow_download:
            raise FileNotFoundError(f"weights not found (set TORCH_HOME to a cache containing the required checkpoints): "
                                    f"{miss} in {checkpoint_dir()}")
        import torch
        from lightglue import ALIKED, LightGlue
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"learned profile requests {device!r}, but this PyTorch interpreter cannot access CUDA; see docs/installation.md")
        self.torch, self.dev = torch, device
        self.ex = ALIKED(max_num_keypoints=max_keypoints, detection_threshold=detection_threshold).eval().to(device)
        self.lg = LightGlue(features="aliked").eval().to(device)

    def _sync(self):
        if self.dev.startswith("cuda"):
            self.torch.cuda.synchronize()

    def _feat(self, gray: np.ndarray, mask: np.ndarray) -> _FeatureView:
        t = self.torch.from_numpy(np.ascontiguousarray(gray)).float()[None, None].to(self.dev) / 255.0
        with self.torch.no_grad():
            f = self.ex.extract(t)
        keypoints = f["keypoints"][0].cpu().numpy()
        keep = inside_feature_mask(keypoints, mask)
        indices = self.torch.from_numpy(np.flatnonzero(keep)).to(self.dev)
        # ALIKED supplies these per-keypoint tensors with shapes [1, N, 2],
        # [1, N, D], and [1, N]. image_size is [1, 2] even when N == 2.
        for field in ("keypoints", "descriptors", "keypoint_scores"):
            f[field] = f[field][:, indices]
        return _FeatureView(f, keypoints[keep])

    def view(self, gray: np.ndarray, mask: np.ndarray) -> _FeatureView:
        """Features of the reference image (inside ``mask``), computed once per reference."""
        return self._feat(gray, mask)

    @staticmethod
    def view_keypoints(view: _FeatureView) -> np.ndarray:
        """(n, 2) pixels of a reference view's keypoints; ``Matches.view_id`` indexes them."""
        return view.keypoints

    def match(self, view: _FeatureView, gray: np.ndarray, mask: np.ndarray) -> Matches:
        self._sync()
        t0 = time.perf_counter()
        current = self._feat(gray, mask)
        if len(view.keypoints) < 2 or len(current.keypoints) < 2:
            return Matches(np.empty((0, 2)), np.empty((0, 2)), time.perf_counter() - t0, np.empty(0, int))
        with self.torch.no_grad():
            result = self.lg({"image0": view.tensors, "image1": current.tensors})
        pairs = result["matches"][0].cpu().numpy()
        self._sync()
        reference_ids, current_ids = pairs.T
        return Matches(view.keypoints[reference_ids], current.keypoints[current_ids],
                       time.perf_counter() - t0, reference_ids)

    def gpu_peak_mb(self) -> float:
        return float(self.torch.cuda.max_memory_allocated() / 2 ** 20) if self.dev.startswith("cuda") else 0.0

    def warm_up(self, size_wh: tuple[int, int]) -> float:
        """One match on random images (CUDA kernels are compiled on first use); returns seconds."""
        w, h = size_wh
        g = np.random.default_rng(0).integers(0, 255, (h, w), dtype=np.uint8)
        g = cv2.GaussianBlur(g, (5, 5), 2)
        m = np.ones((h, w), np.uint8)
        t0 = time.perf_counter()
        self.match(self.view(g, m), g, m)
        return time.perf_counter() - t0


def load_matcher(cfg: LearnedConfig, allow_download: bool = False):
    """The pretrained matcher (imports PyTorch / LightGlue here; raises on any problem)."""
    if cfg.matcher != "aliked+lightglue":
        raise ValueError(f"learned.matcher {cfg.matcher!r}: only 'aliked+lightglue' is supported")
    return AlikedLightGlue(cfg.max_keypoints, cfg.device, allow_download=allow_download,
                           detection_threshold=cfg.detection_threshold)
