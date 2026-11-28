"""
ChestXStudio-VLM: RAD-DINO Vision Core, Canonical 512->518 Preprocessing,
Letterbox-Aware Spatial Localization, and Offline Checkpoints.
Path: execution/vision_core.py

Research and education only. Not a medical device, not a diagnosis.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, Dinov2Config, Dinov2Model

from execution.ensemble_cad import localize_from_cam_grid
from execution.preprocess import (
    _is_dicom_file,
    normalize_cxr_to_rgb,
    resize_dicom_float32_aspect,
    resize_lossless_aspect_image,
)
from execution.train_rulebook_vlm import AUX_CLASSES

BACKBONE_ID = "microsoft/rad-dino"
BACKBONE_REVISION = "110cbc18d5133582e320b43d53bf5c44e410c936"
RAD_DINO_IMAGE_SIZE = 518
RAD_DINO_CACHE_DIM = 512
RAD_DINO_NORM_MEAN = (0.5307, 0.5307, 0.5307)
RAD_DINO_NORM_STD = (0.2583, 0.2583, 0.2583)
VISION_CORE_FORMAT_VERSION = "vision_core_v1"
RESEARCH_ONLY_NOTICE = "Research and education only. Not a medical device, not a diagnosis."


def _load_512_step(image_or_path: Image.Image | str | os.PathLike[str]) -> tuple[Image.Image, int, int]:
    """
    Applies the canonical Task 01 long-side 512px step before `normalize_cxr_to_rgb`
    so inference matches the 512px lossless training cache exactly.
    Note: DICOM inputs were not part of the PNG training cache; when a DICOM path is
    given, `_load_dicom_float32` is resized in float32 without integer rounding.
    """
    if isinstance(image_or_path, Image.Image):
        return resize_lossless_aspect_image(image_or_path, max_dim=RAD_DINO_CACHE_DIM)
    if isinstance(image_or_path, (str, os.PathLike)):
        p = Path(image_or_path)
        if _is_dicom_file(p):
            return resize_dicom_float32_aspect(p, max_dim=RAD_DINO_CACHE_DIM)
        try:
            with Image.open(p) as im:
                im.load()
                return resize_lossless_aspect_image(im, max_dim=RAD_DINO_CACHE_DIM)
        except Exception:
            if p.suffix.lower() in (".dcm", ".dicom") or _is_dicom_file(p):
                return resize_dicom_float32_aspect(p, max_dim=RAD_DINO_CACHE_DIM)
            raise
    raise TypeError(f"Unsupported image input type: {type(image_or_path)!r}")


def preprocess_to_rgb_image(
    image_or_path: Image.Image | str | os.PathLike[str],
    image_size: int = RAD_DINO_IMAGE_SIZE,
) -> Image.Image:
    """
    Applies the long-side 512px step followed by centered black letterbox padding
    and resizing to `(image_size, image_size)` RGB.
    Deliberate difference vs. the RAD-DINO model card (`shortest_edge=518` + center crop):
    letterbox padding preserves full-field cardiothoracic and costophrenic-angle anatomy.
    Note: DICOM inputs were not part of the PNG training cache.
    """
    img_512, _, _ = _load_512_step(image_or_path)
    return normalize_cxr_to_rgb(img_512, image_size=image_size)


def rgb_image_to_tensor(img: Image.Image) -> torch.Tensor:
    """
    Converts an RGB PIL Image to float32 `[3, H, W]` scaled by `/ 255.0` and
    normalized with RAD-DINO constants `(x - 0.5307) / 0.2583`.
    """
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()
    mean = torch.tensor(RAD_DINO_NORM_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(RAD_DINO_NORM_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def preprocess_for_vision_core(
    image_or_path: Image.Image | str | os.PathLike[str],
    image_size: int = RAD_DINO_IMAGE_SIZE,
) -> torch.Tensor:
    """
    Canonical Vision Core preprocessing (`512` aspect step -> letterbox `image_size` RGB -> tensor).
    Note: DICOM inputs were not part of the PNG training cache.
    """
    return rgb_image_to_tensor(preprocess_to_rgb_image(image_or_path, image_size=image_size))


def get_letterbox_meta(image_or_path: Image.Image | str | os.PathLike[str]) -> dict[str, int]:
    """
    Returns `{"width": w, "height": h}` of the unpadded anatomy AFTER the 512px step.
    Note: DICOM inputs were not part of the PNG training cache.
    """
    _, w512, h512 = _load_512_step(image_or_path)
    return {"width": int(w512), "height": int(h512)}


class RadDinoVisionCore(nn.Module):
    """
    Dual-head DINOv2/RAD-DINO multi-label chest X-ray classifier and spatial mapper.
    Research and education only. Not a medical device, not a diagnosis.
    """

    def __init__(
        self,
        backbone: nn.Module | None = None,
        backbone_id: str | None = None,
        backbone_revision: str | None = None,
        dropout_p: float = 0.2,
    ) -> None:
        super().__init__()
        if backbone is None:
            resolved_id = backbone_id if backbone_id is not None else BACKBONE_ID
            resolved_rev = backbone_revision if backbone_revision is not None else BACKBONE_REVISION
            backbone = AutoModel.from_pretrained(resolved_id, revision=resolved_rev)
            self.backbone_id = str(resolved_id)
            self.backbone_revision: str | None = str(resolved_rev) if resolved_rev is not None else None
        else:
            if backbone_id is None:
                self.backbone_id = "injected"
                self.backbone_revision = None
            else:
                self.backbone_id = str(backbone_id)
                self.backbone_revision = str(backbone_revision) if backbone_revision is not None else None

        self.backbone = backbone
        cfg = getattr(backbone, "config", None)
        if cfg is None or not hasattr(cfg, "hidden_size") or not hasattr(cfg, "patch_size"):
            raise ValueError("Backbone must expose `config.hidden_size` and `config.patch_size`.")

        self.hidden_size = int(cfg.hidden_size)
        self.patch_size = int(cfg.patch_size)
        raw_img_size = getattr(cfg, "image_size", RAD_DINO_IMAGE_SIZE)
        if isinstance(raw_img_size, (list, tuple)):
            self.image_size = int(raw_img_size[0])
        else:
            self.image_size = int(raw_img_size)
        self.classes = list(AUX_CLASSES)
        num_classes = len(self.classes)

        self.global_head = nn.Sequential(
            nn.LayerNorm(3 * self.hidden_size),
            nn.Dropout(dropout_p),
            nn.Linear(3 * self.hidden_size, num_classes),
        )
        self.spatial_head = nn.Conv2d(self.hidden_size, num_classes, kernel_size=1)

    def forward_components(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        if pixel_values.ndim != 4:
            raise ValueError(f"Expected 4D pixel_values [B, C, H, W], got shape {tuple(pixel_values.shape)}")
        bsz, _, img_h, img_w = pixel_values.shape
        if img_h % self.patch_size != 0 or img_w % self.patch_size != 0:
            raise ValueError(
                f"Input spatial dims ({img_h}, {img_w}) must be divisible by patch_size={self.patch_size}"
            )
        grid_h = img_h // self.patch_size
        grid_w = img_w // self.patch_size
        num_patches = grid_h * grid_w

        outputs = self.backbone(pixel_values=pixel_values)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        if hidden.ndim != 3 or int(hidden.shape[1]) < 1 + num_patches:
            raise ValueError(
                f"Backbone sequence length {tuple(hidden.shape)} is shorter than 1 + {num_patches} patches"
            )

        cls_token = hidden[:, 0, :]
        patch_tokens = hidden[:, -num_patches:, :]
        patch_mean = patch_tokens.mean(dim=1)
        patch_max = patch_tokens.max(dim=1).values
        global_feat = torch.cat([cls_token, patch_mean, patch_max], dim=-1)
        global_logits = self.global_head(global_feat)

        spatial_in = patch_tokens.transpose(1, 2).contiguous().reshape(bsz, self.hidden_size, grid_h, grid_w)
        spatial_maps = self.spatial_head(spatial_in)
        spatial_logits = torch.logsumexp(spatial_maps.flatten(2), dim=-1) - math.log(float(num_patches))
        logits = 0.7 * global_logits + 0.3 * spatial_logits

        return {
            "logits": logits,
            "global_logits": global_logits,
            "spatial_logits": spatial_logits,
            "spatial_maps": spatial_maps,
        }

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        comps = self.forward_components(pixel_values)
        return comps["logits"], comps["spatial_maps"]

    def set_training_stage(self, stage: str, unfreeze_blocks: int = 6) -> None:
        if stage not in ("A", "B"):
            raise ValueError(f"Invalid training stage {stage!r}; expected 'A' or 'B'.")

        backbone_params = list(self.backbone.parameters())
        if not backbone_params:
            raise ValueError("Backbone has no parameters to configure.")

        for p in backbone_params:
            p.requires_grad = False
        for p in self.global_head.parameters():
            p.requires_grad = True
        for p in self.spatial_head.parameters():
            p.requires_grad = True

        if stage == "A":
            return

        encoder = getattr(self.backbone, "encoder", None)
        layers = getattr(encoder, "layer", None) if encoder is not None else None
        layernorm = getattr(self.backbone, "layernorm", None)
        if encoder is None or layers is None or layernorm is None:
            raise ValueError(
                "Stage 'B' requires `backbone.encoder.layer` and `backbone.layernorm` modules."
            )

        num_blocks = len(layers)
        if num_blocks <= 0:
            raise ValueError("Backbone `encoder.layer` is empty.")
        if (
            not isinstance(unfreeze_blocks, int)
            or isinstance(unfreeze_blocks, bool)
            or unfreeze_blocks < 1
            or unfreeze_blocks > num_blocks
        ):
            raise ValueError(
                f"unfreeze_blocks must be an int in [1, {num_blocks}], got {unfreeze_blocks!r}"
            )

        unfrozen_layer_params = 0
        for block in layers[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
                unfrozen_layer_params += p.numel()

        unfrozen_ln_params = 0
        for p in layernorm.parameters():
            p.requires_grad = True
            unfrozen_ln_params += p.numel()

        if unfrozen_layer_params == 0 or unfrozen_ln_params == 0:
            raise RuntimeError("Stage 'B' did not unfreeze any parameters in encoder.layer or layernorm.")


def localize_spatial_map(
    spatial_map_2d: torch.Tensor | np.ndarray,
    label: str,
    letterbox_meta: dict[str, Any] | None = None,
    image_size: int = RAD_DINO_IMAGE_SIZE,
) -> str:
    """
    Maps a single class's 2D spatial LOGIT grid `[Hm, Wm]` to an anatomical zone string
    via `localize_from_cam_grid`.

    Limitations:
      - `localize_from_cam_grid` returns fixed label-based strings for Cardiomegaly,
        Enlarged Cardiomediastinum, Hernia, Edema, and Emphysema regardless of map values,
        so those strings are not spatial localization evidence.
      - Any non-flat noisy map produces a non-empty zone string.
      - Localization accuracy is not validated clinically or on bounding boxes.
    """
    if label == "Normal" or label not in AUX_CLASSES:
        raise ValueError(f"Unsupported localization label: {label!r}")

    if isinstance(spatial_map_2d, np.ndarray):
        map_t = torch.from_numpy(spatial_map_2d)
    elif isinstance(spatial_map_2d, torch.Tensor):
        map_t = spatial_map_2d
    else:
        raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(spatial_map_2d)!r}")

    if map_t.ndim != 2 or map_t.shape[0] == 0 or map_t.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D spatial map, got shape {tuple(map_t.shape)}")

    map_f = map_t.float()
    if not bool(torch.isfinite(map_f).all()):
        raise ValueError("spatial_map_2d contains non-finite values (NaN, +inf, or -inf)")

    prob = torch.sigmoid(map_f).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(prob, size=(image_size, image_size), mode="bilinear", align_corners=False)

    if letterbox_meta is not None:
        if ("width" not in letterbox_meta and "w" not in letterbox_meta) or (
            "height" not in letterbox_meta and "h" not in letterbox_meta
        ):
            raise ValueError("letterbox_meta must include 'width' and 'height'")
        w = int(letterbox_meta["width"] if "width" in letterbox_meta else letterbox_meta["w"])
        h = int(letterbox_meta["height"] if "height" in letterbox_meta else letterbox_meta["h"])
        if w <= 0 or h <= 0:
            raise ValueError(f"letterbox_meta dimensions must be > 0, got w={w}, h={h}")
        if h != w:
            max_dim = max(h, w)
            pad_top = (max_dim - h) // 2
            pad_bottom = max_dim - h - pad_top
            pad_left = (max_dim - w) // 2
            pad_right = max_dim - w - pad_left

            top = max(0, min(image_size - 1, int(round(pad_top * image_size / max_dim))))
            bottom = max(top + 1, min(image_size, image_size - int(round(pad_bottom * image_size / max_dim))))
            left = max(0, min(image_size - 1, int(round(pad_left * image_size / max_dim))))
            right = max(left + 1, min(image_size, image_size - int(round(pad_right * image_size / max_dim))))
            up = up[:, :, top:bottom, left:right]

    grid_n = max(int(map_t.shape[0]), int(map_t.shape[1]))
    grid_t = F.interpolate(up, size=(grid_n, grid_n), mode="bilinear", align_corners=False)[0, 0]
    grid_np = grid_t.detach().cpu().numpy().astype(np.float32)
    evidence = np.maximum(grid_np - float(np.median(grid_np)), 0.0).astype(np.float32)
    return localize_from_cam_grid(evidence, label)


def _to_valid_temp_float(val: Any) -> float:
    """Converts a scalar number (Python, NumPy, or 0-D Tensor) to a finite positive Python `float`."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"Boolean value is not valid for temperature: {val!r}")

    if isinstance(val, torch.Tensor):
        if val.ndim != 0:
            raise TypeError(f"Expected 0-D tensor for temperature scalar, got {val.ndim}-D")
        if val.dtype == torch.bool or val.is_complex():
            raise TypeError(f"Unsupported tensor dtype for temperature: {val.dtype}")
        if not (
            val.is_floating_point()
            or val.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
        ):
            raise TypeError(f"Unsupported tensor dtype for temperature: {val.dtype}")
        f = float(val.detach().cpu().item())
    elif isinstance(val, np.ndarray):
        if val.ndim != 0:
            raise TypeError(f"Expected 0-D ndarray for temperature scalar, got {val.ndim}-D")
        if not (np.issubdtype(val.dtype, np.integer) or np.issubdtype(val.dtype, np.floating)):
            raise TypeError(f"Unsupported ndarray dtype for temperature: {val.dtype}")
        f = float(val.item())
    elif isinstance(val, (np.integer, np.floating)):
        f = float(val.item())
    elif isinstance(val, (int, float)):
        f = float(val)
    else:
        raise TypeError(f"Expected numeric temperature value, got {type(val).__name__}")

    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"Temperature must be finite and > 0, got {f!r}")
    return f


def _normalize_temperatures(
    temperatures: Any,
) -> float | list[float] | dict[str, float] | None:
    """
    Validates and converts `temperatures` to plain Python `float`, `list[float]`,
    `dict[str, float]`, or `None` so checkpoints remain loadable with `weights_only=True`.
    """
    if temperatures is None:
        return None
    if isinstance(temperatures, (bool, np.bool_)):
        raise TypeError("Boolean value is not valid for temperatures.")

    if isinstance(temperatures, torch.Tensor):
        if temperatures.dtype == torch.bool or temperatures.is_complex():
            raise TypeError(f"Unsupported tensor dtype for temperatures: {temperatures.dtype}")
        if temperatures.ndim == 0:
            return _to_valid_temp_float(temperatures)
        if temperatures.ndim == 1:
            n = int(temperatures.numel())
            if n == 0:
                raise ValueError("temperatures tensor must not be empty.")
            if n != len(AUX_CLASSES):
                raise ValueError(f"1-D temperatures tensor must have {len(AUX_CLASSES)} entries, got {n}")
            return [_to_valid_temp_float(temperatures[i]) for i in range(n)]
        raise ValueError(f"Expected 0-D or 1-D temperatures tensor, got {temperatures.ndim}-D")

    if isinstance(temperatures, np.ndarray):
        if not (np.issubdtype(temperatures.dtype, np.integer) or np.issubdtype(temperatures.dtype, np.floating)):
            raise TypeError(f"Unsupported ndarray dtype for temperatures: {temperatures.dtype}")
        if temperatures.ndim == 0:
            return _to_valid_temp_float(temperatures)
        if temperatures.ndim == 1:
            n = int(temperatures.size)
            if n == 0:
                raise ValueError("temperatures array must not be empty.")
            if n != len(AUX_CLASSES):
                raise ValueError(f"1-D temperatures array must have {len(AUX_CLASSES)} entries, got {n}")
            return [_to_valid_temp_float(temperatures[i]) for i in range(n)]
        raise ValueError(f"Expected 0-D or 1-D temperatures array, got {temperatures.ndim}-D")

    if isinstance(temperatures, (list, tuple)):
        if len(temperatures) == 0:
            raise ValueError("temperatures sequence must not be empty.")
        if len(temperatures) != len(AUX_CLASSES):
            raise ValueError(
                f"temperatures sequence must have {len(AUX_CLASSES)} entries, got {len(temperatures)}"
            )
        return [_to_valid_temp_float(v) for v in temperatures]

    if isinstance(temperatures, dict):
        if len(temperatures) == 0:
            raise ValueError("temperatures dict must not be empty.")
        allowed_classes = set(AUX_CLASSES)
        out: dict[str, float] = {}
        for k, v in temperatures.items():
            if not isinstance(k, str):
                raise TypeError(f"temperatures dict keys must be str, got {type(k).__name__}")
            key_str = str(k)
            if key_str not in allowed_classes:
                raise ValueError(f"Unknown class name in temperatures dict: {key_str!r}")
            out[key_str] = _to_valid_temp_float(v)
        return out

    if isinstance(temperatures, (int, float, np.integer, np.floating)):
        return _to_valid_temp_float(temperatures)

    raise TypeError(f"Unsupported temperatures type: {type(temperatures).__name__}")


def save_vision_core(
    model: RadDinoVisionCore,
    path: str | os.PathLike[str],
    temperatures: Any = None,
    thresholds_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Saves Vision Core weights, plain-dict backbone config, provenance, and metadata."""
    norm_temperatures = _normalize_temperatures(temperatures)
    cfg = model.backbone.config
    if hasattr(cfg, "to_dict"):
        backbone_cfg = cfg.to_dict()
    elif isinstance(cfg, dict):
        backbone_cfg = dict(cfg)
    else:
        raise TypeError(f"Backbone config must provide `to_dict()` or be a dict, got {type(cfg)!r}")

    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "backbone_config": backbone_cfg,
        "backbone_id": model.backbone_id,
        "backbone_revision": model.backbone_revision,
        "image_size": int(model.image_size),
        "patch_size": int(model.patch_size),
        "classes": list(model.classes),
        "norm_mean": list(RAD_DINO_NORM_MEAN),
        "norm_std": list(RAD_DINO_NORM_STD),
        "temperatures": norm_temperatures,
        "thresholds_path": str(thresholds_path) if thresholds_path is not None else None,
        "format_version": VISION_CORE_FORMAT_VERSION,
        "notice": RESEARCH_ONLY_NOTICE,
    }
    torch.save(payload, out_p)
    return out_p


def _build_backbone_from_saved_config(cfg_dict: dict[str, Any]) -> nn.Module:
    model_type = cfg_dict.get("model_type")
    if model_type == "dinov2":
        cfg = Dinov2Config(**cfg_dict)
        return Dinov2Model(cfg)
    raise ValueError(
        f"Unsupported saved backbone model_type: {model_type!r}. Supported types: ['dinov2']."
    )


def load_vision_core(
    path: str | os.PathLike[str],
    device: str | torch.device | None = None,
) -> tuple[RadDinoVisionCore, dict[str, Any]]:
    """
    Loads a saved Vision Core checkpoint purely offline (`weights_only=True`, no `from_pretrained`),
    validates classes/normalization/format_version, converts to float32, and sets eval mode.
    """
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError("Invalid Vision Core checkpoint payload.")

    fmt = ckpt.get("format_version")
    if fmt != VISION_CORE_FORMAT_VERSION:
        raise ValueError(f"Incompatible format_version: {fmt!r} (expected {VISION_CORE_FORMAT_VERSION!r})")

    classes = list(ckpt.get("classes") or [])
    if classes != list(AUX_CLASSES):
        raise ValueError(
            f"Checkpoint classes do not match code AUX_CLASSES (len {len(classes)} vs {len(AUX_CLASSES)})."
        )

    mean = ckpt.get("norm_mean")
    std = ckpt.get("norm_std")
    if (
        not isinstance(mean, (list, tuple))
        or not isinstance(std, (list, tuple))
        or len(mean) != 3
        or len(std) != 3
        or not all(math.isclose(float(a), float(b), abs_tol=1e-6) for a, b in zip(mean, RAD_DINO_NORM_MEAN))
        or not all(math.isclose(float(a), float(b), abs_tol=1e-6) for a, b in zip(std, RAD_DINO_NORM_STD))
    ):
        raise ValueError(f"Checkpoint normalization ({mean}, {std}) does not match code constants.")

    cfg_dict = ckpt.get("backbone_config")
    if not isinstance(cfg_dict, dict):
        raise ValueError("Checkpoint missing dict `backbone_config`.")

    backbone = _build_backbone_from_saved_config(dict(cfg_dict))
    model = RadDinoVisionCore(
        backbone=backbone,
        backbone_id=ckpt.get("backbone_id"),
        backbone_revision=ckpt.get("backbone_revision"),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(dtype=torch.float32)
    if device is not None:
        model = model.to(device=device)
    model.eval()

    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
