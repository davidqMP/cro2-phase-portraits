"""Draw phase portraits of the CrO2 macrospin.

python phase_portraits.py                             the six portraits of README.md
python phase_portraits.py --field 125 --current 1000  one portrait (mT, uA)
"""

import argparse
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from macrospin import CRO2, MU_0, simulate

# Direction from which the sphere is seen, and the axes of the image.
AZIMUTH, ELEVATION = np.radians([-55, 20])
VIEW = np.array(
    [
        np.cos(ELEVATION) * np.cos(AZIMUTH),
        np.cos(ELEVATION) * np.sin(AZIMUTH),
        np.sin(ELEVATION),
    ]
)
RIGHT = np.array([-np.sin(AZIMUTH), np.cos(AZIMUTH), 0])
UP = np.cross(VIEW, RIGHT)
PIXELS = 900


class Portrait(NamedTuple):
    field: float  # external field along z (mT)
    current: float  # (uA)
    m0: tuple  # initial direction
    time: float  # simulation time (ns)
    orbit: float = 0  # draw only the last nanoseconds; 0 draws the whole trajectory


PORTRAITS = [
    Portrait(0, 400, (0, 0.3, 1), 5),
    Portrait(125, -600, (0, 0.1, -1), 3.5),
    Portrait(125, 40, (0, 0.1, -1), 500, orbit=1),
    Portrait(125, 80, (0, 0.1, -1), 100.08, orbit=1),
    Portrait(125, 150, (0, 0.1, -1), 100.02, orbit=1),
    Portrait(125, 800, (0, 0.1, -1), 6),
]


def tube(points, radius):
    return pv.lines_from_points(points).tube(radius=radius, n_sides=16)


def arrow(direction, radius):
    return pv.Arrow(
        direction=direction,
        tip_length=0.2,
        tip_radius=3.4 * radius,
        shaft_radius=radius,
        tip_resolution=40,
        shaft_resolution=40,
    )


def render(add_meshes, scale=1.08, transparent=False):
    """Image of the meshes that add_meshes(plotter) draws."""
    plotter = pv.Plotter(off_screen=True, window_size=(PIXELS, PIXELS))
    plotter.set_background("white")
    plotter.enable_depth_peeling()
    plotter.enable_anti_aliasing("ssaa")
    add_meshes(plotter)
    plotter.camera_position = [tuple(6 * VIEW), (0, 0, 0), (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = scale
    image = plotter.screenshot(return_img=True, transparent_background=transparent)
    plotter.close()
    return image


def add_sphere(plotter):
    """Unit sphere and yz plane of the nanoparticle."""
    sphere = pv.Sphere(radius=0.985, theta_resolution=140, phi_resolution=140)
    plotter.add_mesh(
        sphere, color="lightblue", opacity=0.22, ambient=0.55, smooth_shading=True
    )
    plane = pv.Disc(inner=0, outer=0.985, normal=(1, 0, 0), c_res=240)
    plotter.add_mesh(plane, color="steelblue", opacity=0.18, ambient=0.4)
    angle = np.linspace(0, 2 * np.pi, 400)
    border = np.column_stack([0 * angle, np.cos(angle), np.sin(angle)])
    plotter.add_mesh(tube(0.99 * border, 0.006), color="skyblue", ambient=0.4)


def draw_portrait(ax, portrait):
    """Trajectory of m, its start (gray) and its end (black arrow)."""
    _, m = simulate(
        CRO2,
        portrait.m0,
        field=portrait.field * 1e-3 / MU_0,
        current=portrait.current * 1e-6,
        time=portrait.time * 1e-9,
    )

    def add_trajectory(plotter):
        add_sphere(plotter)
        style = {"color": "royalblue", "ambient": 0.35, "smooth_shading": True}
        if portrait.orbit:
            plotter.add_mesh(tube(m[-round(portrait.orbit * 1000) :], 0.02), **style)
        else:
            plotter.add_mesh(tube(m, 0.012), **style)
            plotter.add_mesh(pv.Sphere(center=m[0], radius=0.04), color="gray")

    def add_end(plotter):
        plotter.add_mesh(arrow(m[-1], 0.016), color="black", lighting=False)

    ax.imshow(render(add_trajectory))
    ax.imshow(render(add_end, transparent=True))
    ax.axis("off")


def draw_axes(ax):
    """Directions x, y and z, seen like the spheres."""
    names = {
        "x": ("red", (1, 0, 0)),
        "y": ("green", (0, 1, 0)),
        "z": ("blue", (0, 0, 1)),
    }

    def add_axes(plotter):
        for color, direction in names.values():
            plotter.add_mesh(arrow(direction, 0.022), color=color, ambient=0.3)

    scale = 1.6
    ax.imshow(render(add_axes, scale, transparent=True))
    for name, (color, direction) in names.items():
        x = PIXELS / 2 * (1 + 1.4 * np.dot(direction, RIGHT) / scale)
        y = PIXELS / 2 * (1 - 1.4 * np.dot(direction, UP) / scale)
        ax.text(x, y, f"$m_{name}$", color=color, fontsize=14, ha="center", va="center")
    ax.axis("off")


def draw_figure(portraits, path):
    plt.rcParams["mathtext.default"] = "regular"
    columns = min(3, len(portraits))
    rows = -(-len(portraits) // columns)
    width, height = 3.8 * columns + 1.4, 4.15 * rows
    figure, axes = plt.subplots(rows, columns, figsize=(width, height), squeeze=False)
    for k, (ax, portrait) in enumerate(zip(axes.flat, portraits)):
        draw_portrait(ax, portrait)
        letter = f"({chr(97 + k)})   " if len(portraits) > 1 else ""
        current = f"{portrait.current:g}".replace("-", "−")
        ax.set_title(f"{letter}{current} μA, {portrait.field:g} mT", fontsize=14)
    figure.subplots_adjust(1.4 / width, 0.01, 0.995, 0.94, wspace=0.03, hspace=0.12)
    draw_axes(figure.add_axes((0, 0.01, 1.7 / width, 1.7 / height)))
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Phase portraits of a CrO2 macrospin.")
    parser.add_argument("--field", type=float, help="external field along z (mT)")
    parser.add_argument("--current", type=float, help="current (uA)")
    parser.add_argument("--time", type=float, default=5, help="simulation time (ns)")
    parser.add_argument("--orbit", type=float, default=0, help="draw only the last ns")
    parser.add_argument("--output", default="phase_portraits.png", help="image file")
    args = parser.parse_args()
    portraits = PORTRAITS
    if args.field is not None or args.current is not None:
        start = (0, 0.1, -1)
        portraits = [
            Portrait(args.field or 0, args.current or 0, start, args.time, args.orbit)
        ]
    draw_figure(portraits, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
