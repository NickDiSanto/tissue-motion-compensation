"""Subpixel stereo disparity and organized reference surface construction."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from liver_tracking.geometry.camera import Camera

def sparse_disparity(gray_l: np.ndarray, gray_r: np.ndarray, uv: np.ndarray, d_range: tuple[float, float], *,
                     guesses: int = 3, window: int = 41, fb_px: float = 0.5, row_px: float = 1.0,
                     min_ncc: float = 0.7) -> np.ndarray:
    """Sub-pixel disparity of textured points by Lucas-Kanade matching left -> right (full
    resolution, rectified). Several starting disparities are tried; the match with the best
    patch correlation wins. NaN where no match passes the forward-backward, same-row, range
    and correlation checks (untextured or noisy points are rejected instead of guessed)."""
    best, best_ncc = np.full(len(uv), np.nan), np.full(len(uv), min_ncc)
    if len(uv) == 0:
        return best
    half = window // 2
    h, w = gray_l.shape
    lo, hi = d_range
    p0 = uv.reshape(-1, 1, 2).astype(np.float32)
    kw = dict(winSize=(window, window), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for d0 in np.linspace(lo, hi, guesses + 2)[1:-1]:
        g = p0 - np.float32([d0, 0])
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(gray_l, gray_r, p0, g.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **kw)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray_r, gray_l, p1, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **kw)
        q = p1.reshape(-1, 2)
        d = uv[:, 0] - q[:, 0]
        ok = ((st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < fb_px)
              & (np.abs(q[:, 1] - uv[:, 1]) < row_px) & (d > lo) & (d < hi)
              & (q[:, 0] > half) & (q[:, 0] < w - half) & (q[:, 1] > half) & (q[:, 1] < h - half))
        for k in np.nonzero(ok)[0]:
            a = cv2.getRectSubPix(gray_l, (window, window), (float(uv[k, 0]), float(uv[k, 1]))).astype(np.float32)
            b = cv2.getRectSubPix(gray_r, (window, window), (float(q[k, 0]), float(q[k, 1]))).astype(np.float32)
            a -= a.mean()
            b -= b.mean()
            ncc = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
            if ncc > best_ncc[k]:
                best[k], best_ncc[k] = d[k], ncc
    return best


def _gaussian_density(img: np.ndarray, s: float, coarse: bool) -> np.ndarray:
    """Gaussian blur of an impulse image. ``coarse``: blur large sigmas (>= 32 px) on a 2x/4x
    area-averaged grid with sigma / k and interpolate back; the extra spread (cell size / sqrt(12))
    is under 1.2 px against sigma >= 32 px, and it is ~4x faster than the exact float64 blur."""
    k = int(min(4, s // 16)) if coarse else 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), float(s))
    h, w = img.shape
    small = cv2.resize(img, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), float(s) * small.shape[1] / w), (w, h), interpolation=cv2.INTER_LINEAR)


def fit_disparity_surface(uv: np.ndarray, d: np.ndarray, mask: np.ndarray, *, sigmas_px=(8, 16, 32, 64),
                          min_weight: float = 6.0, reject_px: float = 0.75, iterations: int = 3,
                          coarse_blur: bool = False, workers: int = 1) -> np.ndarray:
    """Smooth disparity surface (local PLANE fits, Gaussian weights) through scattered
    disparities ``d`` at pixels ``uv``, evaluated on the pixels of ``mask``. Each pixel uses
    the smallest sigma that has ``min_weight`` effective points; points more than
    ``reject_px`` from the surface are dropped and the fit repeated. NaN where even the
    largest sigma has too few points (no extrapolation). ``workers`` > 1 blurs the nine moment
    images of a sigma in parallel threads: the same calls on independent images, so the result is
    identical; it matters with OpenCV 4.x, whose large-sigma GaussianBlur ignores setNumThreads."""
    h, w = mask.shape
    ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
    vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
    keep = np.isfinite(d) & mask[vi, ui]
    out = np.full((h, w), np.nan)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    u0, v0 = w / 2, h / 2
    for it in range(iterations):
        if keep.sum() < min_weight:
            return out
        out[:] = np.nan
        x, y, z = ui[keep] - u0, vi[keep] - v0, d[keep]
        todo = mask.copy()
        for s in sigmas_px:
            def acc(val):
                img = np.zeros((h, w))
                np.add.at(img, (vi[keep], ui[keep]), val)
                # 2 pi s^2: the blurred sum of unit impulses becomes an effective point count
                return _gaussian_density(img, s, coarse_blur) * (2 * np.pi * s * s)
            vals = dict(W=np.ones(len(z)), x=x, y=y, xx=x * x, xy=x * y, yy=y * y, z=z, xz=x * z, yz=y * z)
            if workers > 1:
                with ThreadPoolExecutor(min(workers, len(vals))) as ex:
                    full = dict(zip(vals, ex.map(acc, vals.values())))
                W = full.pop("W")
            else:                                   # sequential: the moments only where they are needed
                W, full = acc(vals.pop("W")), None
            sel = todo & (W >= min_weight)
            if not sel.any():
                continue
            M = {k: v[sel] for k, v in full.items()} if full is not None else \
                {k: acc(val)[sel] for k, val in vals.items()}
            W = W[sel]
            px, py = uu[sel] - u0, vv[sel] - v0
            # moments about the evaluation pixel
            mx, my = M["x"] - px * W, M["y"] - py * W
            mxx = M["xx"] - 2 * px * M["x"] + px ** 2 * W
            myy = M["yy"] - 2 * py * M["y"] + py ** 2 * W
            mxy = M["xy"] - px * M["y"] - py * M["x"] + px * py * W
            A = np.stack([np.stack([W, mx, my], -1), np.stack([mx, mxx, mxy], -1), np.stack([my, mxy, myy], -1)], -2)
            # ridge on the slopes only: points on one side of the pixel fall back to their mean
            A[:, 1, 1] += 0.2 * W * s * s
            A[:, 2, 2] += 0.2 * W * s * s
            b = np.stack([M["z"], M["xz"] - px * M["z"], M["yz"] - py * M["z"]], -1)
            out[sel] = np.linalg.solve(A, b[..., None])[:, 0, 0]
            todo &= ~sel
        if it < iterations - 1:
            r = np.abs(out[vi, ui] - d)
            keep &= np.isfinite(r) & (r < reject_px)
    return out


class ReferenceSurface:
    """3D points of the reference liver on the working-image pixel grid (NaN = none)."""

    def __init__(self, X: np.ndarray, camera: Camera):
        self.camera, self.X = camera, X
        self.points = X[np.isfinite(X).all(-1)]
        if len(self.points) < 100:
            raise ValueError("reference surface has almost no valid points")

    @staticmethod
    def _grid(camera: Camera):
        w, h = camera.size
        return np.meshgrid((np.arange(w) + 0.5) / camera.scale - 0.5, (np.arange(h) + 0.5) / camera.scale - 0.5)

    @classmethod
    def from_disparity(cls, disparity: np.ndarray, mask: np.ndarray, Q: np.ndarray, camera: Camera) -> "ReferenceSurface":
        """Historical single-frame geometry (``feature_tracking``): the median of the valid
        SGBM disparities in a 5x5 full-resolution window and a 3-sigma depth gate."""
        uu, vv = cls._grid(camera)
        d = np.where(mask, disparity, np.nan).astype(np.float32)
        ui, vi = np.round(uu).astype(int).clip(0, d.shape[1] - 1), np.round(vv).astype(int).clip(0, d.shape[0] - 1)
        win = np.stack([np.roll(d, (a, b), (0, 1))[vi, ui] for a in range(-2, 3) for b in range(-2, 3)])
        enough = np.isfinite(win).sum(0) >= 3
        dd = np.full(enough.shape, np.nan)
        dd[enough] = np.nanmedian(win[:, enough], axis=0)
        X = cls._lift(uu, vv, dd, Q)
        z = X[..., 2][np.isfinite(X[..., 2])]
        sig = 1.4826 * max(np.median(np.abs(z - np.median(z))), 1e-9)
        X[~(np.abs(X[..., 2] - np.median(z)) < 3.0 * sig)] = np.nan
        return cls(X, camera)

    @classmethod
    def from_still_pair(cls, gray_l: np.ndarray, gray_r: np.ndarray, mask: np.ndarray, Q: np.ndarray, camera: Camera,
                        d_range: tuple[float, float], *, grid_px: int = 8, window: int = 41,
                        coarse_blur: bool = False, workers: int = 1) -> "ReferenceSurface":
        """Geometry from one rectified full-resolution pair (normally the average of a
        second of STILL frames): sub-pixel matches at textured points (``sparse_disparity``
        on corners and a regular grid), then ``fit_disparity_surface``."""
        m = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
        v, u = np.nonzero(m[::grid_px, ::grid_px])
        pts = [np.c_[u, v] * float(grid_px)]
        c = cv2.goodFeaturesToTrack(gray_l, 5000, 0.005, 4, mask=m)
        if c is not None:
            pts.append(c.reshape(-1, 2))
        uv = np.concatenate(pts)
        d = sparse_disparity(gray_l, gray_r, uv, d_range, window=window)
        ws = (uv + 0.5) * camera.scale - 0.5                # surface is fitted on the working grid
        w, h = camera.size
        small = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        dd = fit_disparity_surface(ws, d, small, coarse_blur=coarse_blur, workers=workers)
        uu, vv = cls._grid(camera)
        out = cls(cls._lift(uu, vv, dd, Q), camera)
        out.matched = (uv[np.isfinite(d)], d[np.isfinite(d)])
        return out

    @classmethod
    def from_xyz(cls, xyz: np.ndarray, camera: Camera, K_raw: np.ndarray, D_raw: np.ndarray, *,
                 valid: np.ndarray | None = None, max_depth_step_m: float = 0.005) -> "ReferenceSurface":
        """Geometry from an externally measured ORGANIZED point cloud instead of stereo (opt-in reference source).

        ``xyz``: (h, w, 3) metres in the camera's optical frame (OpenCV axes), one point per pixel of the RAW
        (distorted) sensor image of size ``camera`` / scale, NaN or ``valid`` False where there is no measurement;
        ``K_raw, D_raw``: that image's intrinsics. The tracker works on the UNDISTORTED working image (pinhole
        ``camera.K``), so every working pixel's ray is mapped to its raw pixel (``projectPoints`` with K_raw, D_raw),
        the measured depth z is interpolated there (bilinear; any missing neighbour or a depth step above
        ``max_depth_step_m`` inside the 3x3 neighbourhood -- an occlusion edge -- gives no point), and the point is
        placed exactly on the working ray: X = z * K^-1 (u, v, 1). Only z is used here; that the measured X, Y agree
        with the intrinsics is checked separately (``xyz_reprojection_error``), never assumed. No depth is invented:
        holes stay NaN (landmarks there get no 3D point)."""
        h, w = xyz.shape[:2]
        if xyz.ndim != 3 or xyz.shape[2] != 3 or tuple(int(round(v * camera.scale)) for v in (w, h)) != tuple(camera.size):
            raise ValueError(f"xyz shape {xyz.shape} does not match the {camera.size} working image at scale {camera.scale}")
        z = np.asarray(xyz[..., 2], np.float32).copy()
        bad = ~np.isfinite(np.asarray(xyz, float)).all(-1) | ~(z > 0)
        if valid is not None:
            bad |= ~np.asarray(valid, bool)
        z[bad] = np.nan
        k3 = np.ones((3, 3), np.uint8)
        zmax = cv2.dilate(np.where(bad, -np.inf, z).astype(np.float32), k3)
        zmin = cv2.erode(np.where(bad, np.inf, z).astype(np.float32), k3)
        with np.errstate(invalid="ignore", over="ignore"):      # +-inf next to holes: NaN / -inf, compares False
            z[(zmax - zmin) > max_depth_step_m] = np.nan        # depth discontinuity: do not interpolate across it
        ww, wh = camera.size
        u, v = np.meshgrid(np.arange(ww, dtype=float), np.arange(wh, dtype=float))
        rays = np.stack([(u - camera.K[0, 2]) / camera.K[0, 0], (v - camera.K[1, 2]) / camera.K[1, 1], np.ones_like(u)], -1)
        raw = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(K_raw, float),
                                np.asarray(D_raw, float).ravel())[0].reshape(wh, ww, 2).astype(np.float32)
        zz = cv2.remap(z, raw[..., 0], raw[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        zz = zz.astype(float)
        zz[~(zz > 0)] = np.nan
        out = cls(rays * zz[..., None], camera)
        out.source = "external organized XYZ"
        return out

    @staticmethod
    def _lift(uu, vv, dd, Q) -> np.ndarray:
        hom = np.stack([uu, vv, dd, np.ones_like(uu)], -1) @ Q.T
        with np.errstate(divide="ignore", invalid="ignore"):
            X = hom[..., :3] / hom[..., 3:4]
        X[~(X[..., 2] > 0)] = np.nan
        return X

    def lookup(self, uv: np.ndarray, T: np.ndarray | None = None) -> np.ndarray:
        """Reference-state 3D point seen at pixels ``uv`` of an image taken at pose ``T``
        (``T`` None: the reference image). With several surface points near a pixel the ones
        nearest the camera win; pixels farther than 2 px from any projected point: NaN."""
        out = np.full((len(uv), 3), np.nan)
        if len(uv) == 0:
            return out
        w, h = self.camera.size
        ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        if T is None:
            ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            out[ok] = self.X[vi[ok], ui[ok]]
            return out
        p = self.points @ T[:3, :3].T + T[:3, 3]
        q = self.camera.project(p)
        ok = self.camera.inside(q)
        idx = np.nonzero(ok)[0]
        idx = idx[np.argsort(-p[idx, 2])]            # far first, so the nearest point is written last
        grid = np.full((h + 4, w + 4), -1, int)      # 2 px padding
        qi = np.round(q[idx]).astype(int) + 2
        grid[qi[:, 1], qi[:, 0]] = idx
        inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        ks = np.nonzero(inside)[0]
        off = [(a, b) for a in range(-2, 3) for b in range(-2, 3)]
        cand = np.stack([grid[vi[ks] + 2 + a, ui[ks] + 2 + b] for a, b in off], 1)      # (n, 25) point indices
        have = cand >= 0
        zc = np.where(have, p[cand, 2], np.inf)
        have &= zc < zc.min(1, keepdims=True) + 0.005        # 5 mm: drop surface behind the front layer
        wgt = np.where(have, np.exp(-0.5 * np.sum((q[cand] - uv[ks][:, None]) ** 2, -1) / 0.8 ** 2) + 1e-12, 0.0)
        tot = wgt.sum(1)
        good = tot > 0
        # weighted mean of the neighbouring surface points: projects within a fraction of a pixel of uv
        out[ks[good]] = (wgt[good][..., None] * self.points[cand[good]]).sum(1) / tot[good][:, None]
        return out
