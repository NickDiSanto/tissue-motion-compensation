"""Rescore an existing independent ray-cast stereo run."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np

WRONG_MM = (3.0, 5.0)


def evaluate(run: dict) -> dict:
    ref, poses = run["reference"], run["poses"]
    if ref is None:
        return {"case": run["case"]["name"], "reference": False}
    R1 = run["R1_pipe"]
    # reference surface: published (R1^T) vs true point along the true ray of the same pixel
    Xp = ref["X_rect"] @ R1
    ok = np.isfinite(ref["P_true"]).all(1)
    e3 = np.linalg.norm(Xp[ok] - ref["P_true"][ok], axis=1) * 1000
    rng_err = (np.linalg.norm(Xp[ok], axis=1) - np.linalg.norm(ref["P_true"][ok], axis=1)) * 1000
    p0 = ref["p0_rect"] @ R1
    p0t = ref["p0_true"]
    good = np.isfinite(p0t).all(1)
    nt = 5
    bias = np.linalg.norm(p0 - p0t, axis=1) * 1000
    out = {"case": run["case"]["name"], "note": run["case"]["note"], "reference": True,
           "ref_surface_mm": {"median": float(np.median(e3)), "p95": float(np.percentile(e3, 95)),
                              "range_bias_median": float(np.median(rng_err)), "points": int(ok.sum())},
           "ref_target_bias_mm": {"targets_median": float(np.nanmedian(bias[:nt][good[:nt]])), "grid_median": float(np.nanmedian(bias[good])),
                                  "grid_p95": float(np.nanpercentile(bias[good], 95))},
           "reference_info": {k: ref["info"].get(k) for k in ("pairs", "surface_points", "reference_features", "build_s")},
           "mask_frac": ref["mask_frac"], "eval_points": int(good.sum())}
    att = [p for p in poses if p["phase"] != "ref"]
    val = [p for p in att if p["valid"]]
    out["availability"] = len(val) / max(len(att), 1)
    out["attempts"] = len(att)
    by_phase = {}
    disp_err, abs_err, est_d, true_d, phases, kinds = [], [], [], [], [], []
    for p in val:
        T = p["T"]
        pt = (ref["p0_rect"] @ T[:3, :3].T + T[:3, 3]) @ R1
        M = p["M"]
        tt = p0t @ M[:3, :3].T + M[:3, 3]
        dE, dT = pt - p0, tt - p0t
        disp_err.append((dE - dT)[good])
        abs_err.append(np.linalg.norm(pt - tt, axis=1)[good])
        est_d.append(dE[good])
        true_d.append(dT[good])
        phases.append(p["phase"])
    if not val:
        return out
    disp_err = np.array(disp_err) * 1000           # (poses, points, 3) mm
    nrm = np.linalg.norm(disp_err, axis=2)
    worst = nrm.max(1)
    tgt = nrm[:, :nt]
    phases = np.array(phases)
    est_d, true_d = np.array(est_d) * 1000, np.array(true_d) * 1000
    for ph in ("still", "move", "hold", "home"):
        m = phases == ph
        if m.any():
            by_phase[ph] = {"poses": int(m.sum()), "target_median_mm": float(np.median(tgt[m])),
                            "target_p95_mm": float(np.percentile(tgt[m], 95)), "all_points_p95_mm": float(np.percentile(nrm[m], 95)),
                            "max_mm": float(nrm[m].max())}
    out["displacement_error"] = by_phase
    out["displacement_error_all"] = {"target_median_mm": float(np.median(tgt)), "target_p95_mm": float(np.percentile(tgt, 95)),
                                     "all_points_p95_mm": float(np.percentile(nrm, 95)), "max_mm": float(nrm.max())}
    out["absolute_error_mm"] = {"median": float(np.median(np.concatenate(abs_err))) * 1000,
                                "p95": float(np.percentile(np.concatenate(abs_err), 95)) * 1000}
    out["wrong_poses"] = {f">{w:g}mm": int((worst > w).sum()) for w in WRONG_MM}
    # displacement scale and per-axis bias on holds (static, so no motion-dependent effects)
    hm = phases == "hold"
    if hm.any():
        e, t = est_d[hm].reshape(-1, 3), true_d[hm].reshape(-1, 3)
        big = np.linalg.norm(t, axis=1) > 2.0
        out["hold_scale"] = float((e[big] * t[big]).sum() / (t[big] ** 2).sum()) if big.any() else None
        out["hold_axis_scale"] = [float((e[big, a] * t[big, a]).sum() / max((t[big, a] ** 2).sum(), 1e-9)) for a in range(3)]
        # error component perpendicular to the true displacement, relative to its length (direction error)
        perp = np.linalg.norm(np.cross(e[big], t[big]), axis=1) / np.linalg.norm(t[big], axis=1) ** 2
        out["hold_direction_error_deg"] = float(np.degrees(np.median(np.arcsin(np.clip(perp, 0, 1))))) if big.any() else None
        out["hold_error_per_axis_mm"] = {"mean": (disp_err[hm][:, :nt].reshape(-1, 3).mean(0)).tolist(),
                                         "rms": np.sqrt((disp_err[hm][:, :nt].reshape(-1, 3) ** 2).mean(0)).tolist()}
    sm = phases == "still"
    if sm.sum() > 3:
        out["still_jitter_mm"] = float(np.median(np.linalg.norm(est_d[sm][:, :nt] - est_d[sm][:, :nt].mean(0), axis=2).std(0)))
        out["still_false_motion_max_mm"] = float(np.linalg.norm(est_d[sm][:, :nt], axis=2).max())
    hm2 = phases == "home"
    if hm2.any():
        out["return_to_start_mm"] = {"median": float(np.median(tgt[hm2])), "max": float(tgt[hm2].max())}
    out["cost_ms_median"] = run["cost_ms_median"]
    out["rejections"] = _count([p["reason"] for p in att if not p["valid"]])
    return out


def _count(items) -> dict:
    out = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trusted_run", type=Path, help="trusted original ray-cast run pickle")
    parser.add_argument("--out", required=True, type=Path, help="new JSON score report")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path")
    with args.trusted_run.open("rb") as stream:
        report = evaluate(pickle.load(stream))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
