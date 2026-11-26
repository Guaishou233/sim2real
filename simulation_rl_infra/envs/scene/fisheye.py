"""Render wide OpenCV fisheye calibrations with native RTX ray lookup tables."""
from __future__ import annotations

from fractions import Fraction
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _distorted_radius(theta, coefficients):
    k1, k2, k3, k4 = coefficients
    t2 = theta * theta
    return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))


def fisheye_ray_tables(width, height, fx, fy, cx, cy, coefficients, full_fov):
    """Map image pixels to USD camera rays and octahedral ray directions back to UV."""
    angles = np.linspace(0, full_fov / 2, 8193)
    radii = _distorted_radius(angles, coefficients)
    if not (0 < full_fov <= 2 * np.pi and min(fx, fy) > 0 and np.all(np.diff(radii) > 0)):
        raise ValueError("Fisheye requires positive focal lengths and an invertible angular domain")
    v, u = np.indices((height, width), dtype=np.float64) + 0.5
    x, y = (u - cx) / fx, (v - cy) / fy
    radius = np.hypot(x, y)
    theta = np.interp(radius, radii, angles)
    scale = np.divide(np.sin(theta), radius, out=np.ones_like(radius), where=radius > 0)
    # USD camera coordinates have +Y up and -Z forward.
    entry = np.stack((x * scale, -y * scale, -np.cos(theta)), axis=-1)
    entry[radius > radii[-1]] = (0, 0, 1)

    # The exit texture is indexed by an octahedral projection of the unit sphere.
    size = max(width, height)
    v, u = (np.indices((size, size), dtype=np.float64) + 0.5) / size
    x, y = 2 * u - 1, 2 * v - 1
    z = 1 - np.abs(x) - np.abs(y)
    fold = np.maximum(-z, 0)
    x = x - np.where(x >= 0, fold, -fold)
    y = y - np.where(y >= 0, fold, -fold)
    lateral = np.hypot(x, y)
    # RTX flips view-space Z before octahedral encoding, placing the forward ray at the center.
    theta = np.arctan2(lateral, z)
    scale = np.divide(_distorted_radius(theta, coefficients), lateral,
                      out=np.zeros_like(theta), where=lateral > 0)
    u, v = (cx + fx * x * scale) / width, (cy - fy * y * scale) / height
    exit_uv = np.stack((u, v, np.zeros_like(u)), axis=-1)
    return entry.astype(np.float32), exit_uv.astype(np.float32)


def _write_exr(path, rgb):
    import av

    encoder = av.CodecContext.create("exr", "w")
    encoder.height, encoder.width = rgb.shape[:2]
    encoder.pix_fmt = "gbrpf32le"
    encoder.time_base = Fraction(1, 1)
    frame = av.VideoFrame.from_ndarray(rgb, format=encoder.pix_fmt)
    packet, = encoder.encode(frame) + encoder.encode(None)
    path.write_bytes(bytes(packet))


@cache
def _lens_files(width, height, fx, fy, cx, cy, coefficients, full_fov):
    # Hold files for the lifetime of the renderer. Clones and resets share the same textures.
    directory = TemporaryDirectory(prefix="simrl-fisheye-")
    folder = Path(directory.name)
    entry, exit_uv = fisheye_ray_tables(width, height, fx, fy, cx, cy, coefficients, full_fov)
    _write_exr(folder / "entry.exr", entry)
    _write_exr(folder / "exit.exr", exit_uv)
    return directory


def spawn_wide_fisheye(prim_path, cfg, translation=None, orientation=None):
    """Keep the calibration in CameraCfg for Newton and author a wide-angle lens for RTX."""
    from isaaclab.sim import spawn_camera
    from pxr import Gf, Sdf

    lens = cfg.distortion
    width, height = lens.image_size
    textures = _lens_files(width, height, lens.fx, lens.fy, lens.cx, lens.cy,
                           (lens.k1, lens.k2, lens.k3, lens.k4), lens.max_fov)
    prim = spawn_camera(prim_path, cfg.replace(distortion=None), translation=translation, orientation=orientation)
    # Headless Kit may use the lens attributes without loading the schema's Python plugin.
    prim.AddAppliedSchema("OmniLensDistortionLutAPI")
    prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token).Set("lut")
    prefix = "omni:lensdistortion:lut:"
    prim.CreateAttribute(prefix + "nominalWidth", Sdf.ValueTypeNames.Float).Set(width)
    prim.CreateAttribute(prefix + "nominalHeight", Sdf.ValueTypeNames.Float).Set(height)
    # The calibrated principal point is already baked into both maps.
    prim.CreateAttribute(prefix + "opticalCenter", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(width / 2, height / 2))
    for name, filename in (("rayEnterDirectionTexture", "entry.exr"), ("rayExitPositionTexture", "exit.exr")):
        prim.CreateAttribute(prefix + name, Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(Path(textures.name) / filename)))
    return prim
