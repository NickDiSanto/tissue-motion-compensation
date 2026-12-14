"""Sanity tests for disparity computation and 3D reprojection."""

import cv2
import numpy as np
import pytest

from liver_tracking.geometry.disparity import compute_disparity, disparity_to_points

F, CX, CY, B = 1800.0, 960.0, 540.0, 0.006  # focal px, principal point, baseline m
RANGE = dict(min_disparity=16, num_disparities=48)  # search [16, 64) px


def _q_matrix():
    """Q as cv2.stereoRectify builds it for a horizontal rig with the right
    camera at +B (CALIB_ZERO_DISPARITY): Z = F * B / d."""
    return np.array([[1, 0, 0, -CX],
                     [0, 1, 0, -CY],
                     [0, 0, 0, F],
                     [0, 0, 1 / B, 0]], float)


def test_constant_disparity_gives_fronto_parallel_plane():
    d = 45.0
    disp = np.full((1080, 1920), d, np.float32)
    pts, colors, pix = disparity_to_points(disp, _q_matrix())
    assert colors is None
    assert len(pts) == disp.size
    np.testing.assert_allclose(pts[:, 2], F * B / d, rtol=1e-6)
    # A known pixel maps back to the pinhole ray x = (u - cx) Z / f.
    i = np.flatnonzero((pix[:, 0] == 1500) & (pix[:, 1] == 200))[0]
    z = F * B / d
    np.testing.assert_allclose(pts[i], [(1500 - CX) * z / F, (200 - CY) * z / F, z], rtol=1e-6)


def test_mask_nan_and_colors():
    disp = np.full((100, 200), 40.0, np.float32)
    disp[:10] = np.nan  # invalid rows must be dropped
    mask = np.zeros_like(disp, bool)
    mask[:50, :100] = True
    image = np.zeros((100, 200, 3), np.uint8)
    image[..., 2] = 255  # pure red in BGR
    pts, colors, pix = disparity_to_points(disp, _q_matrix(), mask=mask, image=image)
    assert len(pts) == 40 * 100  # rows 10..49, cols 0..99
    assert pix[:, 1].min() == 10 and pix[:, 0].max() == 99
    np.testing.assert_allclose(colors, np.tile([1.0, 0.0, 0.0], (len(pts), 1)))  # RGB order


@pytest.mark.parametrize("block_size, presmooth_sigma", [(5, 0.0), (13, 1.5)])
def test_sgbm_recovers_known_shift(block_size, presmooth_sigma):
    """A textured image shifted by a known disparity is recovered in the interior,
    with plain defaults and with the smoothed large-block setting."""
    rng = np.random.default_rng(0)
    left = cv2.GaussianBlur((rng.random((400, 640)) * 255).astype(np.uint8), (5, 5), 0)
    left = cv2.normalize(left, None, 20, 235, cv2.NORM_MINMAX)
    true_d = 40
    right = np.roll(left, -true_d, axis=1)  # x_right = x_left - d
    disp = compute_disparity(left, right, block_size=block_size,
                             presmooth_sigma=presmooth_sigma, **RANGE)
    interior = disp[50:-50, 120:-50]
    assert np.isfinite(interior).mean() > 0.9
    assert np.nanmedian(interior) == pytest.approx(true_d, abs=0.25)


@pytest.mark.parametrize("shift", [16, 63])
def test_matches_on_search_range_boundary_are_invalid(shift):
    """Disparities within 1 px of either end of the [16, 64) search range are
    rejected. (Content whose true disparity lies *outside* the range is not
    reliably rejected -- SGBM returns wrong in-range values -- which is why the
    search range is a required argument.)"""
    rng = np.random.default_rng(1)
    left = cv2.GaussianBlur((rng.random((300, 500)) * 255).astype(np.uint8), (5, 5), 0)
    left = cv2.normalize(left, None, 20, 235, cv2.NORM_MINMAX)
    right = np.roll(left, -shift, axis=1)
    disp = compute_disparity(left, right, **RANGE)
    assert np.isfinite(disp[50:-50, 120:-50]).mean() < 0.05


def test_disparity_to_points_matches_full_image_reprojection():
    """The masked reprojection gives the same points, in the same (row-major) order,
    as cv2.reprojectImageTo3D on the whole image followed by masking."""
    import cv2
    from liver_tracking.geometry.disparity import disparity_to_points
    rng = np.random.default_rng(0)
    h, w = 120, 160
    disp = rng.uniform(17, 62, (h, w)).astype(np.float32)
    disp[rng.random((h, w)) < 0.3] = np.nan
    disp[5, 5] = -3.0                                   # behind the camera after reprojection
    mask = rng.random((h, w)) < 0.7
    Q = np.array([[1, 0, 0, -80.3], [0, 1, 0, -60.7], [0, 0, 0, 1867.0], [0, 0, 1 / 0.00594, 0]])
    xyz = cv2.reprojectImageTo3D(np.nan_to_num(disp, nan=0.0), Q)
    keep = np.isfinite(disp) & (xyz[..., 2] > 0) & mask
    vv, uu = np.nonzero(keep)
    ref = xyz[vv, uu].astype(np.float64)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    pts, colors, pix = disparity_to_points(disp, Q, mask=mask, image=img)
    np.testing.assert_array_equal(pix, np.stack([uu, vv], axis=1))
    np.testing.assert_allclose(pts, ref, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(colors, img[vv, uu][:, ::-1] / 255.0)
    pts2, _, pix2 = disparity_to_points(disp, Q)       # no mask
    assert len(pts2) == int((np.isfinite(disp) & (xyz[..., 2] > 0)).sum())
