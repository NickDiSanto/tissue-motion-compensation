"""Render portfolio assets from the installed CPU demo's generated fixture and event log."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from evaluation.perception.figures import INK, STYLE, plt
from liver_tracking.recordings.synthetic import fixture_runtime, known_pose, render_scene, stereo_views
from liver_tracking.visualization.overlay import OutlineModel


PAPER = "#f2f5f9"
MUTED = "#40556d"
BORDER = "#cfdae6"
TARGETS = {
    "left": ("Target A", "#0083ab"),
    "right": ("Target B", "#a85417"),
}
# A small subset of the original frame sequence. Each rejected frame is retained.
FRAMES = [4, 5, 8, 11, 12, 13, 14, 15, 17, 20]
DURATIONS_MS = [1500, 800, 650, 850, 550, 550, 550, 1400, 650, 1500]


def text(draw, xy, value, size, *, bold=False, color=INK, anchor=None):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    draw.text(xy, value, font=ImageFont.truetype(face, size), fill=color, anchor=anchor)


def marker(draw, point, name, radius=7):
    x, y = point
    shape = (x - radius, y - radius, x + radius, y + radius)
    color = TARGETS[name][1]
    if name == "left":
        draw.ellipse(shape, fill=color, outline="white", width=2)
    else:
        draw.rectangle(shape, fill=color, outline="white", width=2)


def load_pose_sequence(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    poses = {row["frame"]: row for row in rows if row["kind"] == "pose"}
    if sorted(poses) != list(range(5, 21)) or [n for n, row in poses.items() if not row["valid"]] != [12, 13, 14]:
        raise ValueError("expected the installed CPU demo's original pose sequence and blank frames")
    return poses


def reference():
    runtime = fixture_runtime()
    scene = render_scene()
    left, right = stereo_views(scene, np.eye(4))
    for i in range(5):
        stamp = (i + 1) * 0.1
        runtime.add_right(right, stamp)
        runtime.process_left(left, stamp, i)
    return scene, runtime


def annotated_frame(scene, runtime, outline, index, poses, size):
    if index == 4:
        source = runtime.reference_image()
        points = runtime.targets
    elif not poses[index]["valid"]:
        source = np.full_like(scene, 128)
        points = {}
    else:
        k = index - 4
        truth = known_pose((0, 0.4 * k, 0.3 * k), (0.6 * k, -0.3 * k, 0.5 * k))
        source, _ = stereo_views(scene, truth)
        pts = poses[index]["targets_m"]
        points = {name: pts[name]["now"] for name in TARGETS}
    source = source.copy()
    if index == 4 or poses[index]["valid"]:
        matrix = np.eye(4) if index == 4 else np.asarray(poses[index]["T_current_from_reference"])
        mask = outline.silhouette(matrix).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(source, contours, -1, (246, 246, 234), 2, lineType=cv2.LINE_AA)
    rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
    panel = Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(panel)
    for name in TARGETS:
        if name not in points:
            continue
        px, py = runtime.camera.project(np.asarray(points[name])[None])[0]
        u, v = px * size[0] / source.shape[1], py * size[1] / source.shape[0]
        marker(draw, (u, v), name, radius=8)
        text(draw, (u + 11, v - 26), "A" if name == "left" else "B", 19, bold=True, color="white")
    return panel


def displacement_series(poses):
    return {
        name: {i: 1000 * np.linalg.norm(row["targets_m"][name]["displacement"])
               if row["valid"] else None for i, row in poses.items()}
        for name in TARGETS
    }


def hero_frame(scene, runtime, outline, index, poses, series):
    card = Image.new("RGB", (960, 458), PAPER)
    draw = ImageDraw.Draw(card)
    text(draw, (22, 20), "Two-target tracking and recovery", 34, bold=True)
    text(draw, (23, 59), "Synthetic stereo · conventional CPU tracking · selected frames, slowed", 17, color=MUTED)
    image_box = (484, 342)
    card.paste(annotated_frame(scene, runtime, outline, index, poses, image_box), (22, 89))
    draw.rounded_rectangle((520, 89, 938, 431), radius=11, fill="white", outline=BORDER)
    if index == 4:
        state, colour = "Reference ready", MUTED
    elif not poses[index]["valid"]:
        state, colour = "Tracking lost", TARGETS["right"][1]
    elif index == 15:
        state, colour = "Recovered on the same reference", TARGETS["left"][1]
    else:
        state, colour = "Accepted pose", INK
    text(draw, (542, 111), state, 20, bold=True, color=colour)
    text(draw, (542, 142), f"Frame {index}  ·  displacement magnitude (mm)", 15, color=MUTED)

    x0, y0, x1, y1 = 578, 191, 909, 369
    x = lambda n: x0 + (n - 5) * (x1 - x0) / 15  # noqa: E731
    upper = 5 * (int(max(v for s in series.values() for v in s.values() if v is not None) / 5) + 1)
    y = lambda n: y1 - n * (y1 - y0) / upper  # noqa: E731
    draw.rectangle((x(11.5), y0, x(14.5), y1), fill="#edf1f6")
    text(draw, (x(13), y0 + 6), "blank", 13, color=MUTED, anchor="mt")
    for tick in range(0, upper + 1, 5):
        py = y(tick)
        draw.line((x0, py, x1, py), fill=BORDER)
        text(draw, (x0 - 8, py), str(tick), 13, color=MUTED, anchor="rm")
    for tick in [5, 10, 15, 20]:
        text(draw, (x(tick), y1 + 8), str(tick), 13, color=MUTED, anchor="mt")
    for offset, (name, (label, accent)) in enumerate(TARGETS.items()):
        legend_x = 579 + offset * 145
        marker(draw, (legend_x, 408), name, radius=6)
        text(draw, (legend_x + 11, 399), label, 15, color=MUTED)
        # Do not bridge an invalid frame. Draw only individual contiguous segments.
        prev = None
        for frame, value in series[name].items():
            if frame > index:
                break
            if value is None:
                prev = None
                continue
            point = (x(frame), y(value))
            if prev is not None:
                draw.line((prev, point), fill=accent, width=3)
            if frame == index:
                marker(draw, point, name, radius=5)
            prev = point
    return card


def animation_palette(frames):
    """Keep annotation colors stable while sharing a palette across all GIF frames."""
    atlas = Image.new("RGB", (240 * len(frames), 115))
    for index, frame in enumerate(frames):
        atlas.paste(frame.resize((240, 115), Image.Resampling.LANCZOS), (240 * index, 0))
    reserved = [INK, PAPER, MUTED, BORDER, "white", "#edf1f6", *(color for _, color in TARGETS.values())]
    scene_colors = 256 - len(reserved)
    palette = atlas.quantize(colors=scene_colors).getpalette()[:3 * scene_colors]
    for color in reserved:
        palette.extend(ImageColor.getrgb(color))
    template = Image.new("P", (1, 1))
    template.putpalette(palette)
    return template


def depth_figure(runtime, poses, destination):
    xyz = runtime.surface.X * 1000
    valid = np.isfinite(xyz).all(axis=-1)
    points = xyz[valid][::8]
    with plt.rc_context({**STYLE, "svg.hashsalt": "liver-tracking-qualitative"}):
        fig = plt.figure(figsize=(9.1, 4.15), layout="constrained")
        a = fig.add_subplot(121)
        depth = a.imshow(np.ma.masked_where(~valid, xyz[..., 2]), cmap="Blues", vmin=149, vmax=151)
        a.set(title="Depth on the reference pixel grid", xlabel="Image x (px)", ylabel="Image y (px)")
        fig.colorbar(depth, ax=a, location="bottom", shrink=.84, ticks=[149, 150, 151], label="Reference depth (mm)")
        b = fig.add_subplot(122, projection="3d", computed_zorder=False)
        b.scatter(*points.T, c=points[:, 2], cmap="viridis", norm=depth.norm, s=2, alpha=.4, linewidths=0, zorder=2)
        for name, (label, color) in TARGETS.items():
            ref = runtime.targets[name] * 1000
            path = np.array([np.asarray(r["targets_m"][name]["now"]) * 1000 if r["valid"] else [np.nan] * 3
                             for r in poses.values()])
            glyph = "o" if name == "left" else "s"
            b.scatter(*ref, s=65, color="white", marker=glyph, edgecolors=color, linewidths=1.4, label=label, depthshade=False, zorder=6)
            b.plot(*path.T, color=color, linewidth=2.1, zorder=5)
            b.scatter(*path[-1], s=40, color=color, marker=glyph, depthshade=False, zorder=7)
        b.set(xlabel="Camera x (mm)", ylabel="Camera y (mm)", zlabel="Depth (mm)",
              title="Reference points and estimated paths")
        b.set_zticks([150, 155, 160])
        b.view_init(elev=25, azim=-131)
        b.legend(loc="upper left", frameon=False, fontsize=9)
        fig.suptitle("Metric reconstruction and target paths · synthetic stereo", fontweight="bold")
        fig.savefig(destination, dpi=195)
        plt.close(fig)


def social_card(preview):
    card = Image.new("RGB", (1200, 600), PAPER)
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, 1200, 8), fill="#1b68a6")
    text(draw, (48, 65), "Vision-guided", 56, bold=True)
    text(draw, (48, 132), "tissue tracking", 56, bold=True)
    text(draw, (48, 199), "& motion", 56, bold=True)
    text(draw, (48, 266), "compensation", 56, bold=True)
    text(draw, (50, 412), "Learned visual correspondence", 24, color=MUTED)
    text(draw, (50, 447), "Metric 3D pose and robotic feedback", 24, color=MUTED)
    draw.rounded_rectangle((580, 51, 1151, 549), radius=15, fill="white", outline=BORDER)
    card.paste(preview, (596, 67))
    text(draw, (605, 503), "Generated stereo · conventional CPU illustration", 18, color=MUTED)
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True, help="events.jsonl from liver-demo")
    parser.add_argument("--out-dir", type=Path, required=True, help="empty destination for visual assets")
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("choose a new or empty output directory")
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    poses = load_pose_sequence(args.events)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scene, runtime = reference()
    outline = OutlineModel(runtime.surface, runtime.ref_mask_working)
    series = displacement_series(poses)
    cards = [hero_frame(scene, runtime, outline, n, poses, series) for n in FRAMES]
    palette = animation_palette(cards)
    frames = [card.quantize(palette=palette, dither=Image.Dither.NONE) for card in cards]
    frames[0].save(args.out_dir / "tracking-recovery.gif", save_all=True, append_images=frames[1:],
                   duration=DURATIONS_MS, loop=0, optimize=False, disposal=2)
    depth_figure(runtime, poses, args.out_dir / "synthetic-geometry.png")
    image = annotated_frame(scene, runtime, outline, 20, poses, (539, 412))
    social_card(image).save(args.out_dir / "social-preview.jpg", quality=91, optimize=True, subsampling=0)


if __name__ == "__main__":
    main()
