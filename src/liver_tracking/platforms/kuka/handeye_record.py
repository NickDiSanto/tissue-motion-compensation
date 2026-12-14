"""READ-ONLY recorder of paired stationary poses for ``handeye.py fit`` (listens to TF only; sends nothing).

The operator (Lowell, with his own procedure) brings the robot to rest at a pose with the board in view, then presses
Enter here. For ``--window`` seconds the recorder samples the LATEST available transforms
    <base>   -> <flange>   (robot TF; frame names from the workstation inspection, not assumed)
    <camera> -> <board>    (charuco_tracker.py TF; published only for detections with RMS < 1 px)
and appends ONE averaged row only if, over the window, both transforms were updated (each one's newest stamp is
younger than --max-age), both stayed still (spread <= --max-spread-mm / --max-spread-deg), and enough board
detections arrived. Because both must be still, the two streams need no common timestamp. Nothing is invented: a
refused pose writes nothing and says why.

  PYTHONPATH=src /usr/bin/python3 -m liver_tracking.platforms.kuka.handeye_record --base <base> --flange <flange> \
      --camera camera_color_optical_frame --board charuco_board --out outputs/live/handeye/pairs.csv
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from liver_tracking.platforms.kuka.camera_base_fit import quat_matrix
from liver_tracking.platforms.kuka.handeye import COLUMNS, angle_deg, log_so3


def average_still(samples, max_spread_mm: float, max_spread_deg: float):
    """samples: list of (x, y, z, qx, qy, qz, qw). Returns the averaged pose as the same 7 values, or raises with
    the reason if the pose moved. Rotation mean: chordal mean (project the mean matrix); exact for still data."""
    if not samples:
        raise ValueError("no samples")
    t = np.array([s[:3] for s in samples], float)
    rs = [quat_matrix(s[3:7]) for s in samples]
    spread_mm = 1000 * float(np.max(np.linalg.norm(t - t.mean(0), axis=1)))
    u, _, vt = np.linalg.svd(sum(rs) / len(rs))
    rm = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    spread_deg = max(angle_deg(rm.T @ r) for r in rs)
    if spread_mm > max_spread_mm or spread_deg > max_spread_deg:
        raise ValueError(f"not still: {spread_mm:.2f} mm / {spread_deg:.2f} deg spread")
    w = log_so3(rm)
    th = float(np.linalg.norm(w))
    axis = w / th if th > 0 else np.array([1.0, 0, 0])
    q = [*(axis * math.sin(th / 2)), math.cos(th / 2)]
    return [*t.mean(0), *q], spread_mm, spread_deg


def main(argv=None) -> int:  # pragma: no cover - needs ROS 2, the robot TF and the ChArUco tracker
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("base", "flange", "camera", "board"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=float, default=1.0)
    ap.add_argument("--max-age", type=float, default=0.5)
    ap.add_argument("--max-spread-mm", type=float, default=0.5)
    ap.add_argument("--max-spread-deg", type=float, default=0.2)
    ap.add_argument("--min-board-samples", type=int, default=10)
    a = ap.parse_args(argv)
    import rclpy
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = rclpy.create_node("handeye_record_readonly")
    buf = Buffer()
    TransformListener(buf, node)
    new = not a.out.exists()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if new:
        a.out.write_text(",".join(COLUMNS) + "\n")
    n_rows = len(a.out.read_text().splitlines()) - 1

    def latest(parent, child):
        tf = buf.lookup_transform(parent, child, Time())
        tr, q = tf.transform.translation, tf.transform.rotation
        return tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9, (tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w)

    print("READ-ONLY. Robot at rest + board in view, then Enter (q + Enter quits).")
    try:
        while input(f"[{n_rows} poses] Enter = record, q = quit: ").strip().lower() != "q":
            got = {"robot": {}, "board": {}}
            end = time.monotonic() + a.window
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.02)
                for key, (p, c) in (("robot", (a.base, a.flange)), ("board", (a.camera, a.board))):
                    try:
                        st, v = latest(p, c)
                        got[key][st] = v                  # one entry per distinct stamp
                    except Exception:
                        pass
            now = node.get_clock().now().nanoseconds * 1e-9
            try:
                for key, need in (("robot", 3), ("board", a.min_board_samples)):
                    if len(got[key]) < need:
                        raise ValueError(f"only {len(got[key])} distinct {key} samples (need {need}): is it published?")
                    if now - max(got[key]) > a.max_age:
                        raise ValueError(f"{key} transform stale ({now - max(got[key]):.2f} s)")
                robot, rs_mm, rs_deg = average_still(list(got["robot"].values()), a.max_spread_mm, a.max_spread_deg)
                board, bs_mm, bs_deg = average_still(list(got["board"].values()), a.max_spread_mm, a.max_spread_deg)
            except ValueError as e:
                print(f"  REFUSED, nothing written: {e}")
                continue
            with open(a.out, "a") as f:
                f.write(",".join([str(n_rows)] + [f"{v:.9f}" for v in [*robot, *board]]) + "\n")
            print(f"  pose {n_rows}: robot spread {rs_mm:.2f} mm/{rs_deg:.2f} deg, board {bs_mm:.2f} mm/{bs_deg:.2f} deg"
                  f" ({len(got['board'])} detections)")
            n_rows += 1
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
