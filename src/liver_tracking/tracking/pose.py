"""Robust PnP, spatial balancing, and conditional anatomical target uncertainty."""

from __future__ import annotations
import cv2
import numpy as np

def _pose(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(np.asarray(rvec, float))[0], np.ravel(tvec)
    return T


def rotation_deg(T: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(T[:3, :3])[0])))


def target_sigma_mm(X: np.ndarray, K: np.ndarray, T: np.ndarray, points: np.ndarray, sigma_px: float) -> float:
    """Largest predicted 1-sigma position error (mm, 3D norm) over ``points`` on the liver,
    from the pose covariance of the inlier reprojections. Formal (independent errors), so
    optimistic, but it exposes badly conditioned poses (few or clustered inliers)."""
    rvec = cv2.Rodrigues(T[:3, :3])[0]
    J = cv2.projectPoints(X.astype(np.float64), rvec, T[:3, 3].copy(), K, None)[1][:, :6]
    H = J.T @ J
    try:
        C = sigma_px ** 2 * np.linalg.inv(H + 1e-9 * np.trace(H) * np.eye(6) * 1e-3)
    except np.linalg.LinAlgError:
        return float("inf")
    worst = 0.0
    eps = 1e-6
    for p in points:
        base = T[:3, :3] @ p
        D = np.zeros((3, 6))
        D[:, 3:] = np.eye(3)
        for k in range(3):
            dr = rvec.copy()
            dr[k] += eps
            D[:, k] = (cv2.Rodrigues(dr)[0] @ p - base) / eps
        worst = max(worst, float(np.sqrt(max(np.trace(D @ C @ D.T), 0.0))))
    return worst * 1000


def balanced_subset(uv: np.ndarray, cell_px: int, per_cell: int) -> np.ndarray:
    """Indices of at most ``per_cell`` points per image cell, chosen evenly through the list
    (deterministic). Most texture sits on one highlight patch; without this its hundreds of
    points outvote the rest of the liver and fix the rotation from a tiny area."""
    cell = np.floor(uv[:, 0] / cell_px).astype(np.int64) * 100003 + np.floor(uv[:, 1] / cell_px).astype(np.int64)
    order = np.argsort(cell, kind="stable")
    _, start, count = np.unique(cell[order], return_index=True, return_counts=True)
    # cells with at most per_cell points keep all of them; fuller cells keep the evenly spaced
    # positions np.linspace(0, c - 1, per_cell) (distinct after truncation because c > per_cell)
    small = count <= per_cell
    keep = [order[np.repeat(small, count)]]
    for a, c in zip(start[~small], count[~small]):
        keep.append(order[a + _spaced(int(c), per_cell)])
    return np.sort(np.concatenate(keep))


_SPACED: dict = {}


def _spaced(c: int, n: int) -> np.ndarray:
    """``np.linspace(0, c - 1, n).astype(int)`` for c > n (memoised: balanced_subset runs twice per pose)."""
    k = (c, n)
    if k not in _SPACED:
        if len(_SPACED) > 4096:
            _SPACED.clear()
        _SPACED[k] = np.linspace(0, c - 1, n).astype(int)
    return _SPACED[k]


def solve_pose(X: np.ndarray, uv: np.ndarray, K: np.ndarray, *, threshold_px: float, iterations: int,
               prior: np.ndarray | None = None, balance: tuple[int, int] | None = None
               ) -> tuple[np.ndarray | None, np.ndarray]:
    """Rigid pose from 3D-2D pairs: RANSAC with a minimal solver (AP3P), then refinement on
    the inliers. ``balance`` (cell_px, per_cell): the pose is found on a spatially balanced
    subset (``balanced_subset``); the inlier mask always covers ALL pairs. ``prior``: the
    previous pose, offered as one extra hypothesis (used only if it explains more pairs)."""
    n = len(X)
    none = np.zeros(n, bool)
    if n < 6:
        return None, none
    X_all, uv_all = np.asarray(X, np.float64), np.asarray(uv, np.float64)
    if balance is not None:
        sub = balanced_subset(uv_all, *balance)
        T, _ = solve_pose(X_all[sub], uv_all[sub], K, threshold_px=threshold_px, iterations=iterations, prior=prior)
        if T is None:
            return None, none
        p = X_all @ T[:3, :3].T + T[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.hypot(K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2] - uv_all[:, 0],
                         K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2] - uv_all[:, 1])
        return T, (e < threshold_px) & (p[:, 2] > 0)
    X, uv = X_all, uv_all

    def error(T):
        p = X @ T[:3, :3].T + T[:3, 3]
        z = np.where(p[:, 2] > 1e-6, p[:, 2], np.nan)
        e = np.hypot(K[0, 0] * p[:, 0] / z + K[0, 2] - uv[:, 0], K[1, 1] * p[:, 1] / z + K[1, 2] - uv[:, 1])
        return np.where(np.isfinite(e), e, np.inf)

    candidates = []
    cv2.setRNGSeed(0)                                   # deterministic results
    ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, reprojectionError=float(threshold_px),
                                             iterationsCount=int(iterations), confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
    if ok and inl is not None and len(inl) >= 6:
        candidates.append(_pose(rvec, tvec))
    if prior is not None:
        candidates.append(prior)
    best, best_in = None, none
    for T in candidates:
        e = error(T)
        inl = e < threshold_px
        for _ in range(3):
            if inl.sum() < 6:
                break
            r, t = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy())
            T = _pose(r, t)
            inl = error(T) < threshold_px
        if np.isfinite(T).all() and inl.sum() >= 6 and inl.sum() > best_in.sum():
            best, best_in = T, inl
    return best, best_in


def reprojection_error(X: np.ndarray, uv: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Return N pixel residual magnitudes for reference points (N, 3) in metres.

    `T` maps into the current camera and `K` projects onto the same pixel grid
    as `uv` (N, 2). Points behind the camera have infinite residual.
    """
    p = np.asarray(X, float) @ T[:3, :3].T + T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.hypot(K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2] - uv[:, 0], K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2] - uv[:, 1])
    return np.where(np.isfinite(e) & (p[:, 2] > 0), e, np.inf)


def unique_observations(src: np.ndarray, lid: np.ndarray) -> np.ndarray:
    """Index of one observation per landmark: a direct match before a track before a keyframe
    match (direct matches are re-measured from the reference every frame; tracks can slide)."""
    if len(lid) == 0:
        return np.empty(0, dtype=np.intp)
    rank = np.where(src == 0, 0, np.where(src == 1, 1, 2))
    order = np.lexsort((rank, lid))
    first = np.r_[True, lid[order][1:] != lid[order][:-1]]
    return np.sort(order[first])


def conditional_target_sigma(X, uv, K, T, points, sigma_px: float, ref_sigma_m: float, cell_px: float = 96.0):
    """Formal 1-sigma 3D position error (m) of ``points`` under the ASSUMED model: independent
    image noise ``sigma_px`` per UNIQUE landmark, plus a reference-depth error of ``ref_sigma_m``
    along the reference viewing ray that is common to all landmarks in an image cell of
    ``cell_px`` (reference depth errors are spatially correlated). Calibration errors, wrong
    matches and errors larger than assumed are NOT included. Returns (image part, reference
    part, combined), each the maximum over ``points``."""
    X = np.asarray(X, float)
    rvec = cv2.Rodrigues(T[:3, :3])[0]
    tvec = T[:3, 3].copy()
    J = cv2.projectPoints(X, rvec, tvec, K, None)[1][:, :6].reshape(len(X), 2, 6)
    A = np.einsum("nij,nik->jk", J, J) / sigma_px ** 2
    try:
        Ai = np.linalg.inv(A + 1e-12 * np.trace(A) * np.eye(6))
    except np.linalg.LinAlgError:
        return float("inf"), float("inf"), float("inf")
    C_img = Ai
    eps = 1e-4                                                   # 0.1 mm along the ray
    du = (cv2.projectPoints(X * (1 + eps / X[:, 2:3]), rvec, tvec, K, None)[0].reshape(-1, 2)
          - cv2.projectPoints(X, rvec, tvec, K, None)[0].reshape(-1, 2)) / eps     # px per m of reference depth error
    cells = np.floor(uv / cell_px).astype(np.int64)
    key = cells[:, 0] * 100003 + cells[:, 1]
    B = np.zeros((6, 6))
    for k in np.unique(key):
        m = key == k
        b = np.einsum("nij,ni->j", J[m], du[m]) / sigma_px ** 2      # effect of one common depth error in this cell
        B += np.outer(b, b) * ref_sigma_m ** 2
    C_ref = Ai @ B @ Ai
    out = []
    for C in (C_img, C_ref, C_img + C_ref):
        worst, base = 0.0, None
        for p in points:
            base = T[:3, :3] @ p
            D = np.zeros((3, 6))
            D[:, 3:] = np.eye(3)
            for k in range(3):
                dr = rvec.copy()
                dr[k] += 1e-6
                D[:, k] = (cv2.Rodrigues(dr)[0] @ p - base) / 1e-6
            worst = max(worst, float(np.sqrt(max(np.trace(D @ C @ D.T), 0.0))))
        out.append(worst)
    return tuple(out)


def support_diagnostics(X, uv, inl, src, lid, T, camera, points, ref_sigma_mm: float) -> dict:
    """What actually supports a pose: unique landmarks, their image coverage, how often a
    landmark is observed more than once, and the CONDITIONAL target uncertainty (see
    ``conditional_target_sigma``; it assumes the calibration and the reference model)."""
    out = {}
    if not inl.any():
        return out
    l = lid[inl]
    _, counts = np.unique(l, return_counts=True)
    u = np.nonzero(inl)[0][unique_observations(src[inl], l)]
    # different identities at the same image point and 3D point (a keyframe feature on a reference feature)
    near = 0
    if len(u) > 1:
        from scipy.spatial import cKDTree
        image_points = uv[u]
        reference_points = X[u]
        d, neighbours = cKDTree(image_points).query(image_points, k=2)
        dX = np.linalg.norm(reference_points - reference_points[neighbours[:, 1]], axis=1)
        near = int(((d[:, 1] < 1.0) & (dX < 0.001)).sum())
    cells = np.unique(np.floor(uv[u] / 32).astype(int), axis=0)
    e = reprojection_error(X[u], uv[u], camera.K, T)
    rms = float(np.sqrt(np.mean(e ** 2)))
    keep = u[balanced_subset(uv[u], 4, 1)]                       # one landmark per 4 px: physical duplicates count once
    si, sr, sc = conditional_target_sigma(X[keep], uv[keep], camera.K, T, points, max(rms, 0.5), ref_sigma_mm / 1000)
    out.update({"unique_inlier_landmarks": int(len(u)), "repeated_landmark_share": float((counts > 1).mean()),
                "observations_per_landmark": float(counts.mean()), "near_duplicate_identities": near,
                "unique_inlier_cells_32px": int(len(cells)),
                "unique_by_source": {k: int((src[u] == c).sum() if c < 2 else (src[u] >= 2).sum()) for k, c in (("direct", 0), ("track", 1), ("keyframe", 2))},
                "unique_rmse_px": rms, "sigma_image_mm": si * 1000, "sigma_reference_mm": sr * 1000, "sigma_conditional_mm": sc * 1000})
    return out
