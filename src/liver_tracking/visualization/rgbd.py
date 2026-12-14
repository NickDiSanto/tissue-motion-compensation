"""Diagnostic images and reports for RGB-D reference and replay."""

from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
from liver_tracking.reference.organized import _jsonable
from liver_tracking.reference.rgbd import CaptureResult

def diagnostic_image(result: CaptureResult) -> np.ndarray | None:
    """Reference image with the liver mask outline, consistent depth inside it (green) and missing / removed depth
    inside it (red), and the verdict: what the operator looks at before tracking."""
    if result.image is None or result.mask is None:
        return None
    img = result.image.copy()
    ok = np.isfinite(result.xyz_m[..., 2]) if result.xyz_m is not None else np.zeros(result.mask.shape, bool)
    over = img.copy()
    over[result.mask & ok] = (0, 200, 0)
    over[result.mask & ~ok] = (0, 0, 255)
    img = cv2.addWeighted(img, 0.6, over, 0.4, 0)
    cs, _ = cv2.findContours(result.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
    d = result.diagnostics or {}
    import textwrap
    lines = [("ACCEPTED" if result.ok else "REFUSED") + f"  coverage {d.get('mask_coverage', float('nan')):.0%}"
             f"  liver depth {1000 * d.get('liver_median_depth_m', float('nan')):.0f} mm"]
    for r in result.reasons:
        lines += textwrap.wrap(r, 84)
    cv2.rectangle(img, (0, 0), (img.shape[1], 10 + 17 * len(lines)), (0, 0, 0), -1)      # readable banner
    for k, line in enumerate(lines):
        colour = ((0, 255, 0) if result.ok else (0, 0, 255)) if k == 0 else (0, 165, 255)
        cv2.putText(img, line, (6, 18 + 17 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1, cv2.LINE_AA)
    return img

def report_capture(res: CaptureResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = diagnostic_image(res)
    if img is not None:
        cv2.imwrite(str(out_dir / "reference_capture.png"), img)
    (out_dir / "reference_capture.json").write_text(json.dumps(_jsonable({"ok": res.ok, "reasons": res.reasons,
                                                                          **(res.diagnostics or {})}), indent=1))
    print(("ACCEPTED" if res.ok else "REFUSED") + ": " + ("; ".join(res.reasons) or
          f"coverage {res.diagnostics['mask_coverage']:.0%}, liver depth {1000 * res.diagnostics['liver_median_depth_m']:.0f} mm"))

def _target_sheet(rec, rows, names, K, res, path, n_tiles=11):
    tiles = [cv2.resize(diagnostic_image(res), (320, 240))]
    pick = [rows[int(k)] for k in np.linspace(0, len(rows) - 1, min(n_tiles, len(rows)))] if rows else []
    for r in pick:
        t = cv2.resize(rec.colour(r["frame"]), (320, 240))
        for n in names:
            if r["valid"] and f"{n}_u" in r:
                cv2.circle(t, (int(r[f"{n}_u"] / 2), int(r[f"{n}_v"] / 2)), 6, (0, 255, 0), 2)
                cv2.putText(t, n, (int(r[f"{n}_u"] / 2) + 7, int(r[f"{n}_v"] / 2) - 6), 0, 0.4, (0, 255, 0), 1)
        cv2.putText(t, f"#{r['frame']} {'valid' if r['valid'] else 'INVALID'}", (6, 18), 0, 0.5,
                    (0, 255, 0) if r["valid"] else (0, 0, 255), 2)
        tiles.append(t)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))
