"""Tiny overlapping photographs of one synthetic sky sphere, for real Hugin runs."""
import numpy as np
import tifffile
from PIL import ImageCms
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
SIZE = (480, 320)
HFOV = 55.


def sphere_texture():
    rng = np.random.default_rng(7)
    noise = rng.random((720, 1440, 3))
    fine = gaussian_filter(noise, (1.2, 1.2, 0))
    coarse = gaussian_filter(rng.random((720, 1440)), 6)
    image = (fine - fine.min()) / np.ptp(fine) * .7 + ((coarse - coarse.min()) / np.ptp(coarse))[..., None] * .3
    return image.astype(np.float32)


def view(texture, yaw, pitch=0., size=SIZE, hfov=HFOV):
    width, height = size
    focal = width / 2 / np.tan(np.radians(hfov) / 2)
    x, y = np.meshgrid(np.arange(width) - (width - 1) / 2, np.arange(height) - (height - 1) / 2)
    rays = np.stack((x, y, np.full_like(x, focal)), -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = rays @ Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix().T
    lon = np.arctan2(rays[..., 0], rays[..., 2])
    lat = np.arcsin(rays[..., 1].clip(-1, 1))
    th, tw = texture.shape[:2]
    coordinates = [(lat / np.pi + .5) * (th - 1), (lon / (2 * np.pi) + .5) * (tw - 1)]
    pixels = np.stack([map_coordinates(texture[..., c], coordinates, order=1, mode="wrap") for c in range(3)], -1)
    return (2000 + pixels * 55000).astype(np.uint16)


def write(path, pixels, profile=SRGB, **options):
    tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=profile, **options)
    return path


def photographs(folder, yaws=(-22., 0., 22.)):
    texture = sphere_texture()
    return [write(folder / f"frame-{index}.tif", view(texture, yaw)) for index, yaw in enumerate(yaws)]
