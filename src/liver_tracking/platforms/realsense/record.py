"""Capture RGB, depth and both IR streams from a RealSense camera."""

import argparse
from pathlib import Path
import time

WIDTH, HEIGHT, FPS = 640, 480, 30
CAPTURE_INTERVAL = 0
ROOT = Path('outputs/realsense_dataset')


def main(argv: list[str] | None = None) -> int:
    """Record synchronized image sets. Import the camera SDK only when recording."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    import cv2
    import numpy as np

    try:
        import pyrealsense2 as rs
    except ModuleNotFoundError as exc:
        if exc.name != "pyrealsense2":
            raise
        parser.exit(1, "RealSense capture requires pyrealsense2 in this Python environment.\n")

    dirs = {name: ROOT / name for name in ('left', 'right', 'rgb', 'depth')}
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.infrared, 1, WIDTH, HEIGHT, rs.format.y8, FPS)
    config.enable_stream(rs.stream.infrared, 2, WIDTH, HEIGHT, rs.format.y8, FPS)
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    profile = pipeline.start(config)
    recording = False
    last_capture = 0
    count = 0
    try:
        sensor = profile.get_device().first_depth_sensor()
        depth_scale = sensor.get_depth_scale()
        (ROOT / 'depth_scale.txt').write_text(str(depth_scale) + '\n')
        # Uncomment to disable the IR projector for passive stereo.
        # sensor.set_option(rs.option.emitter_enabled, 0)
        print('SPACE: Save four images | R: Toggle recording | Q: Quit')
        print(f'Depth scale: {depth_scale} meters per unit')
        while True:
            frames = pipeline.wait_for_frames()
            lf = frames.get_infrared_frame(1)
            rf = frames.get_infrared_frame(2)
            cf = frames.get_color_frame()
            df = frames.get_depth_frame()
            if not all((lf, rf, cf, df)):
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            left = np.asanyarray(lf.get_data())
            right = np.asanyarray(rf.get_data())
            rgb = np.asanyarray(cf.get_data())
            depth = np.asanyarray(df.get_data())
            depth_vis = np.clip(depth.astype(np.float32) * depth_scale / 4 * 255, 0, 255).astype(np.uint8)
            depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
            depth_vis[depth == 0] = 0
            tiles = [cv2.cvtColor(left, cv2.COLOR_GRAY2BGR), cv2.cvtColor(right, cv2.COLOR_GRAY2BGR), rgb.copy(), depth_vis]
            for tile, label in zip(tiles, ('Left IR', 'Right IR', 'RGB', 'Depth')):
                cv2.putText(tile, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            preview = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
            cv2.putText(preview, f'Sets: {count} | Recording: {recording}', (15, HEIGHT - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('RealSense D415', preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                recording = not recording
            now = time.monotonic()
            if key == 32 or (recording and now - last_capture >= CAPTURE_INTERVAL):
                name = f'{time.time_ns()}.png'
                images = dict(left=left, right=right, rgb=rgb, depth=depth)
                paths = [dirs[k] / name for k in images]
                try:
                    for path, image in zip(paths, images.values()):
                        if not cv2.imwrite(str(path), image):
                            raise IOError(f'Could not save {path}')
                except Exception:
                    for path in paths:
                        path.unlink(missing_ok=True)
                    raise
                count += 1
                last_capture = now
                print(f'Saved image set: {name}')
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print(f'Total image sets saved: {count}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
