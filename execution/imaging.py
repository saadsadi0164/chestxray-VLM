"""
ChestXStudio-VLM: Radiograph I/O & Intensity Normalization
Path: execution/imaging.py

Lightweight (NumPy + Pillow only) helpers shared by the dataset builder, trainer,
CAD engine and inference pipeline so every stage sees pixels the same way:
  - `load_xray_image`: opens a file with EXIF orientation applied, keeping 12/16-bit depth.
  - `to_grayscale_float32`: bit-depth-safe 2D float array from any PIL mode.
  - `normalize_cxr_to_rgb`: the 1st-99th percentile stretch used for ALL VLM training
    images and v2 inference (must stay byte-identical between the two).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image, ImageOps

VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# PIL modes whose raw array is NOT a direct intensity map (palette indices, alpha, colour spaces).
_CONVERT_TO_L_MODES = {"1", "P", "PA", "CMYK", "YCbCr", "LAB", "HSV"}
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def load_xray_image(source: str | os.PathLike[str] | Image.Image) -> Image.Image:
    """Opens a radiograph (path or PIL image), applies EXIF rotation and fully decodes it."""
    img = source if isinstance(source, Image.Image) else Image.open(source)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    img.load()
    return img


def to_grayscale_float32(image: Image.Image, luma: bool = True) -> np.ndarray:
    """
    Returns a 2D float32 intensity array without clipping 12/16-bit data
    (PIL's `.convert('L')` / `.convert('RGB')` saturate everything above 255).

    `luma=True` uses ITU-R 601 weights for colour inputs; `luma=False` uses a plain
    channel mean (the convention `normalize_cxr_to_rgb` was trained with).
    """
    if image.mode == "PA":
        image = image.convert("RGBA")
    elif image.mode in _CONVERT_TO_L_MODES:
        image = image.convert("L")
    if image.mode == "LA":
        image = image.getchannel("L")

    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.float32)
        if luma:
            return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        return rgb.mean(axis=-1)
    if arr.ndim == 3:
        return arr[..., 0].astype(np.float32)
    return np.asarray(image.convert("L"), dtype=np.float32)


def normalize_cxr_to_rgb(pil_img: Image.Image, image_size: int = 512) -> Image.Image:
    """
    Uniform 1st-99th percentile grayscale contrast normalization applied to every training
    image and to v2 adapter inputs, so the VLM cannot exploit dataset-specific intensity
    histograms as shortcuts. Output: `image_size` x `image_size` 8-bit RGB.
    """
    arr_f = to_grayscale_float32(pil_img, luma=False)

    p1, p99 = np.percentile(arr_f, [1.0, 99.0])
    if p99 > p1:
        arr_f = np.clip((arr_f - p1) / (p99 - p1), 0.0, 1.0) * 255.0
    elif float(arr_f.max()) > float(arr_f.min()):
        arr_f = (arr_f - float(arr_f.min())) / (float(arr_f.max()) - float(arr_f.min())) * 255.0
    else:
        arr_f = np.zeros_like(arr_f)

    rgb = Image.fromarray(arr_f.astype(np.uint8)).convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = rgb.resize((image_size, image_size), _BILINEAR)
    return rgb


def display_rgb(image: Image.Image) -> Image.Image:
    """8-bit RGB preview of any radiograph (percentile-stretched, original aspect ratio)."""
    arr_f = to_grayscale_float32(image)
    p1, p99 = np.percentile(arr_f, [1.0, 99.0])
    if p99 > p1:
        arr_f = np.clip((arr_f - p1) / (p99 - p1), 0.0, 1.0) * 255.0
    return Image.fromarray(arr_f.astype(np.uint8)).convert("RGB")


def image_size_from_header(path: str | os.PathLike[str]) -> tuple[int, int] | None:
    """Reads (width, height) from the file header only (no pixel decode)."""
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def describe_image(image: Any) -> str:
    """Short human-readable description, e.g. '2496x2048 L'."""
    try:
        return f"{image.size[0]}x{image.size[1]} {image.mode}"
    except Exception:
        return "unknown image"
