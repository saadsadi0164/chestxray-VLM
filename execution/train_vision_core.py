"""
ChestXStudio-VLM: Two-Stage Vision Core Trainer (Stage A Linear Probe + Stage B Fine-Tune)
Path: execution/train_vision_core.py
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import transformers
from transformers import get_cosine_schedule_with_warmup

from execution.vision_core import (
    RAD_DINO_IMAGE_SIZE,
    RadDinoVisionCore,
    save_vision_core,
)
from execution.vision_data import (
    atomic_write_json,
    atomic_write_text,
    build_dataloaders,
    sha256_file,
    validate_and_split_inputs,
)
from execution.vision_loss import SourceMaskedAsymmetricLoss, combined_vision_loss
from execution.vision_metrics import (
    build_go_no_go_report,
    check_val_group_counts,
    evaluate_val_select,
)

LOGGER = logging.getLogger(__name__)

# Training hyperparameters and gates are fixed constants. Only the schedule, the backbone LR, ASL
# gamma_neg and the selection metric can be overridden, via configure_schedule() from the CLI
# (Amendment 01); the defaults reproduce the original run exactly.
STAGE_A_EPOCHS = 2
STAGE_B_EPOCHS = 8
TOTAL_EPOCHS = STAGE_A_EPOCHS + STAGE_B_EPOCHS  # 10
# Deadline guard (Study 2): Stage B also backpropagates through unfrozen backbone blocks, so its first epoch is
# estimated conservatively from the last Stage A epoch.
STAGE_B_FIRST_EPOCH_FACTOR = 2.5
DEADLINE_SAFETY = 1.15
STAGE_A_LR = 1e-3
STAGE_B_BACKBONE_LR = 2e-5
STAGE_B_HEADS_LR = 3e-4
WEIGHT_DECAY = 1e-2
STAGE_B_WARMUP_FRACTION = 0.10
STAGE_B_UNFREEZE_BLOCKS = 6
GRAD_CLIP_NORM = 1.0
ASL_GAMMA_NEG = 4.0
SELECTION_METRIC = "pooled"
SELECTION_METRICS = ("pooled", "source_stratified")
# Study 3 recipe knobs (defaults = off, reproducing Study 2 exactly).
EMA_DECAY = 0.0  # 0 = no EMA; else weights are evaluated and saved as an exponential moving average
STAGE_B_LLRD = 1.0  # layer-wise LR decay across unfrozen backbone blocks (1.0 = one LR for all blocks)
TRAIN_AUGMENTATION = "v31"  # "v31" (downscale-and-back etc.) or "mild" (see vision_data._augment_cxr_mild)

_SCHEDULE_DEFAULTS = {
    "STAGE_A_EPOCHS": STAGE_A_EPOCHS,
    "STAGE_B_EPOCHS": STAGE_B_EPOCHS,
    "STAGE_B_BACKBONE_LR": STAGE_B_BACKBONE_LR,
    "ASL_GAMMA_NEG": ASL_GAMMA_NEG,
    "SELECTION_METRIC": SELECTION_METRIC,
    "EMA_DECAY": EMA_DECAY,
    "STAGE_B_LLRD": STAGE_B_LLRD,
    "TRAIN_AUGMENTATION": TRAIN_AUGMENTATION,
}


def configure_schedule(
    stage_a_epochs: int | None = None,
    stage_b_epochs: int | None = None,
    stage_b_backbone_lr: float | None = None,
    asl_gamma_neg: float | None = None,
    selection_metric: str | None = None,
    ema_decay: float | None = None,
    stage_b_llrd: float | None = None,
    augmentation: str | None = None,
) -> dict[str, Any]:
    """
    Sets the overridable training constants for this process (None keeps the default) and
    returns the effective values. Always starts from the original defaults, so calls never stack.
    """
    global STAGE_A_EPOCHS, STAGE_B_EPOCHS, TOTAL_EPOCHS, STAGE_B_BACKBONE_LR, ASL_GAMMA_NEG, SELECTION_METRIC
    global EMA_DECAY, STAGE_B_LLRD, TRAIN_AUGMENTATION
    from execution.vision_data import TRAIN_AUGMENTATIONS

    ema = float(_SCHEDULE_DEFAULTS["EMA_DECAY"] if ema_decay is None else ema_decay)
    llrd = float(_SCHEDULE_DEFAULTS["STAGE_B_LLRD"] if stage_b_llrd is None else stage_b_llrd)
    aug = str(_SCHEDULE_DEFAULTS["TRAIN_AUGMENTATION"] if augmentation is None else augmentation)
    if not (math.isfinite(ema) and (ema == 0.0 or 0.9 <= ema < 1.0)):
        raise ValueError(f"ema_decay must be 0 (off) or in [0.9, 1), got {ema}")
    if not (math.isfinite(llrd) and 0.5 <= llrd <= 1.0):
        raise ValueError(f"stage_b_llrd must be in [0.5, 1], got {llrd}")
    if aug not in TRAIN_AUGMENTATIONS:
        raise ValueError(f"augmentation must be one of {TRAIN_AUGMENTATIONS}, got {aug!r}")
    a = int(_SCHEDULE_DEFAULTS["STAGE_A_EPOCHS"] if stage_a_epochs is None else stage_a_epochs)
    b = int(_SCHEDULE_DEFAULTS["STAGE_B_EPOCHS"] if stage_b_epochs is None else stage_b_epochs)
    lr = float(_SCHEDULE_DEFAULTS["STAGE_B_BACKBONE_LR"] if stage_b_backbone_lr is None else stage_b_backbone_lr)
    g = float(_SCHEDULE_DEFAULTS["ASL_GAMMA_NEG"] if asl_gamma_neg is None else asl_gamma_neg)
    sm = str(_SCHEDULE_DEFAULTS["SELECTION_METRIC"] if selection_metric is None else selection_metric)
    if a < 1 or b < 1:
        raise ValueError(f"stage_a_epochs and stage_b_epochs must be >= 1, got {a}, {b}")
    if not (math.isfinite(lr) and 0.0 < lr < 1e-2):
        raise ValueError(f"stage_b_backbone_lr must be in (0, 1e-2), got {lr}")
    if not (math.isfinite(g) and 0.0 <= g <= 8.0):
        raise ValueError(f"asl_gamma_neg must be in [0, 8], got {g}")
    if sm not in SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {SELECTION_METRICS}, got {sm!r}")
    STAGE_A_EPOCHS, STAGE_B_EPOCHS, TOTAL_EPOCHS = a, b, a + b
    STAGE_B_BACKBONE_LR, ASL_GAMMA_NEG, SELECTION_METRIC = lr, g, sm
    EMA_DECAY, STAGE_B_LLRD, TRAIN_AUGMENTATION = ema, llrd, aug
    return {
        "stage_a_epochs": a,
        "stage_b_epochs": b,
        "stage_b_backbone_lr": lr,
        "asl_gamma_neg": g,
        "selection_metric": sm,
        "ema_decay": ema,
        "stage_b_llrd": llrd,
        "augmentation": aug,
    }


class WeightEma:
    """
    Exponential moving average of every floating-point model tensor (parameters and buffers), with the usual
    warm-up `decay_t = min(decay, (1 + n) / (10 + n))`. `applied(model)` temporarily swaps the averaged weights in
    (for validation and checkpoint saving) and restores the training weights afterwards.
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        sd = model.state_dict()
        for k, sh in self.shadow.items():
            sh.mul_(d).add_(sd[k].detach().float(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "updates": self.updates, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if float(state["decay"]) != self.decay or set(state["shadow"]) != set(self.shadow):
            raise ValueError("EMA state does not match this model/configuration")
        self.updates = int(state["updates"])
        for k, v in state["shadow"].items():
            self.shadow[k].copy_(v.to(self.shadow[k].device))

    @contextlib.contextmanager
    def applied(self, model: torch.nn.Module):
        sd = model.state_dict()
        backup = {k: sd[k].detach().clone() for k in self.shadow}
        with torch.no_grad():
            for k, sh in self.shadow.items():
                sd[k].copy_(sh.to(sd[k].dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for k, b in backup.items():
                    sd[k].copy_(b)
MAX_NON_FINITE_LOSS_EVENTS = 2
MAX_NON_FINITE_GRAD_EVENTS = 3
MAX_CONSECUTIVE_OVERFLOW_SKIPS = 20
DRY_RUN_VAL_MAX_ROWS = 32
LOG_EVERY_N_STEPS = 10

DOCUMENTED_LIMITATIONS: list[str] = [
    "CheXpert blank (unlabeled) values are trained as negatives.",
    "Shared images between sources from NIH ChestX-ray14 (ChestX-Det, likely SIIM) are not checked beyond exact decoded pixel matches.",
    "SIIM positives-only data can teach a source shortcut.",
    "The up-to-5% random border crop during training can remove lung apices or costophrenic angles.",
]


class TrainingAbortedError(RuntimeError):
    """Raised when non-finite or overflow safety limits abort training."""


def _save_vision_core_atomic(model: RadDinoVisionCore, target_path: Path) -> Path:
    """Writes a Vision Core checkpoint via temp file in the same directory + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.name}.tmp.", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_vision_core(model, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _atomic_torch_save(payload: Any, target_path: Path) -> Path:
    """Atomically saves a PyTorch state checkpoint via temp file + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.name}.tmp.", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _write_jsonl_atomic(records: list[dict[str, Any]], target_path: Path) -> Path:
    """Atomically writes complete JSONL history so resumed epochs never leave torn/duplicate rows."""
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    return atomic_write_text(target_path, text)


def _read_jsonl_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _inspect_git_state(cwd: Path | None = None) -> dict[str, Any]:
    """Captures HEAD commit and dirty status gracefully even if .git is inaccessible in sandboxes."""
    repo_cwd = str(cwd or Path.cwd())
    try:
        commit_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        status_res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit_sha = commit_res.stdout.strip()
        dirty = bool(status_res.stdout.strip())
        return {"commit": commit_sha, "uncommitted_changes": dirty, "available": True}
    except Exception as exc:
        return {"commit": "unavailable", "uncommitted_changes": None, "available": False, "error": str(exc)}


def resolve_device(requested: str | torch.device | None = None) -> torch.device:
    """
    Resolves training device: single GPU cuda:0 if CUDA available (even when multiple GPUs
    are visible), else mps if available, else cpu.
    """
    if isinstance(requested, torch.device):
        dev = requested
    elif requested is not None and str(requested).lower() != "auto":
        req = str(requested).lower()
        if req == "cuda":
            dev = torch.device("cuda:0")
        else:
            dev = torch.device(req)
    else:
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")

    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda:0")
    return dev


def _amp_context(device: torch.device) -> contextlib.AbstractContextManager[None]:
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)
    return contextlib.nullcontext()


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _capture_rng_states(dl_generator: torch.Generator) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "dl_generator": dl_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_states(rng_state: dict[str, Any], dl_generator: torch.Generator) -> None:
    random.setstate(rng_state["python_random"])
    np.random.set_state(rng_state["numpy_random"])
    torch.set_rng_state(rng_state["torch_cpu"])
    dl_generator.set_state(rng_state["dl_generator"])
    if torch.cuda.is_available() and "torch_cuda" in rng_state:
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])


def _is_no_decay_param(name: str, param: torch.nn.Parameter) -> bool:
    return name.endswith(".bias") or name == "bias" or param.ndim <= 1


def build_stage_a_optimizer(model: RadDinoVisionCore) -> torch.optim.AdamW:
    """Stage A optimizer: heads only, lr=1e-3, weight_decay=1e-2."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found for Stage A")
    return torch.optim.AdamW(trainable, lr=STAGE_A_LR, weight_decay=WEIGHT_DECAY)


def build_stage_b_optimizer(model: RadDinoVisionCore) -> torch.optim.AdamW:
    """
    Stage B optimizer: backbone lr=2e-5, heads lr=3e-4, weight_decay=1e-2 with 0.0
    on biases and 1-D parameters (LayerNorm weights/biases).
    """
    backbone_decay: list[torch.nn.Parameter] = []
    backbone_no_decay: list[torch.nn.Parameter] = []
    heads_decay: list[torch.nn.Parameter] = []
    heads_no_decay: list[torch.nn.Parameter] = []

    seen_ids: set[int] = set()
    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        seen_ids.add(id(p))
        if _is_no_decay_param(name, p):
            backbone_no_decay.append(p)
        else:
            backbone_decay.append(p)

    for prefix, mod in (("global_head", model.global_head), ("spatial_head", model.spatial_head)):
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            seen_ids.add(id(p))
            full_name = f"{prefix}.{name}"
            if _is_no_decay_param(full_name, p):
                heads_no_decay.append(p)
            else:
                heads_decay.append(p)

    extra_trainable = [p for _, p in model.named_parameters() if p.requires_grad and id(p) not in seen_ids]
    for p in extra_trainable:
        if p.ndim <= 1:
            heads_no_decay.append(p)
        else:
            heads_decay.append(p)

    param_groups: list[dict[str, Any]] = []
    if STAGE_B_LLRD != 1.0:
        # Study 3: layer-wise LR decay. Block i of N gets lr * llrd ** (N - 1 - i); non-block backbone
        # parameters (final LayerNorm) keep the top LR.
        import re as _re

        n_blocks = len(model.backbone.encoder.layer)
        groups: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
        for name, p in model.backbone.named_parameters():
            if not p.requires_grad:
                continue
            m = _re.search(r"encoder\.layer\.(\d+)\.", name)
            tag = f"L{int(m.group(1)):02d}" if m else "top"
            groups.setdefault((tag, _is_no_decay_param(name, p)), []).append(p)
        for (tag, no_decay), params in sorted(groups.items()):
            depth = (n_blocks - 1 - int(tag[1:])) if tag != "top" else 0
            param_groups.append({
                "params": params, "lr": STAGE_B_BACKBONE_LR * (STAGE_B_LLRD ** depth),
                "weight_decay": 0.0 if no_decay else WEIGHT_DECAY,
                "group_name": f"backbone_{'no_decay' if no_decay else 'decay'}_{tag}",
            })
    else:
        if backbone_decay:
            param_groups.append(
                {"params": backbone_decay, "lr": STAGE_B_BACKBONE_LR, "weight_decay": WEIGHT_DECAY, "group_name": "backbone_decay"}
            )
        if backbone_no_decay:
            param_groups.append(
                {"params": backbone_no_decay, "lr": STAGE_B_BACKBONE_LR, "weight_decay": 0.0, "group_name": "backbone_no_decay"}
            )
    if heads_decay:
        param_groups.append(
            {"params": heads_decay, "lr": STAGE_B_HEADS_LR, "weight_decay": WEIGHT_DECAY, "group_name": "heads_decay"}
        )
    if heads_no_decay:
        param_groups.append(
            {"params": heads_no_decay, "lr": STAGE_B_HEADS_LR, "weight_decay": 0.0, "group_name": "heads_no_decay"}
        )

    if not param_groups:
        raise ValueError("No trainable parameters found for Stage B")
    return torch.optim.AdamW(param_groups)


def compute_stage_b_warmup_steps(total_steps: int) -> int:
    if total_steps < 2:
        return 0
    return min(total_steps - 1, max(1, int(round(STAGE_B_WARMUP_FRACTION * total_steps))))


def build_stage_b_scheduler(optimizer: torch.optim.Optimizer, total_steps: int):
    warmup = compute_stage_b_warmup_steps(int(total_steps))
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup,
        num_training_steps=int(total_steps),
    )


def _enter_stage_train_mode(model: RadDinoVisionCore, stage: str) -> None:
    model.train()
    if stage == "A":
        model.backbone.eval()


def _iter_windows(dataloader, grad_accum: int):
    """Yields accumulation windows `[batch_0, ..., batch_{k-1}]` (reading batches first)."""
    window: list[dict[str, Any]] = []
    for batch in dataloader:
        window.append(batch)
        if len(window) >= grad_accum:
            yield window
            window = []
    if window:
        yield window


def run_accumulation_window(
    model: RadDinoVisionCore,
    criterion: SourceMaskedAsymmetricLoss,
    optimizer: torch.optim.Optimizer,
    window: list[dict[str, Any]],
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    scheduler: Any = None,
    state_counters: dict[str, int] | None = None,
    batch_loss_override: Callable[[int, torch.Tensor, dict[str, Any]], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """
    Runs one optimizer-step accumulation window.
    """
    if state_counters is None:
        state_counters = {
            "non_finite_loss_events": 0,
            "non_finite_grad_events": 0,
            "consecutive_overflow_skips": 0,
            "optimizer_steps": 0,
            "scheduler_steps": 0,
        }

    if not window:
        return {"status": "empty_window", "stepped": False, "loss": None}

    n_per_batch = [float(b["mask"].sum().item()) for b in window]
    total_mask_sum = float(sum(n_per_batch))
    if total_mask_sum <= 0.0:
        optimizer.zero_grad(set_to_none=True)
        return {
            "status": "skipped_zero_mask",
            "stepped": False,
            "loss": None,
            "total_mask_sum": 0.0,
        }

    optimizer.zero_grad(set_to_none=True)
    weighted_loss_val = 0.0

    for b_idx, (batch, n_i) in enumerate(zip(window, n_per_batch)):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        with _amp_context(device):
            components = model.forward_components(pixel_values)
            loss_i = combined_vision_loss(components, targets, mask, criterion)

        if batch_loss_override is not None:
            loss_i = batch_loss_override(b_idx, loss_i, batch)

        if not bool(torch.isfinite(loss_i)):
            optimizer.zero_grad(set_to_none=True)
            state_counters["non_finite_loss_events"] += 1
            return {
                "status": "non_finite_loss",
                "stepped": False,
                "loss": float(loss_i.detach().item()),
                "batch_index": b_idx,
                "non_finite_loss_events": state_counters["non_finite_loss_events"],
                "abort": state_counters["non_finite_loss_events"] >= MAX_NON_FINITE_LOSS_EVENTS,
            }

        if n_i <= 0.0:
            continue
        weight = n_i / total_mask_sum
        scaled_loss = loss_i * weight
        weighted_loss_val += float(loss_i.detach().item()) * weight

        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if scaler is not None:
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP_NORM))
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
        stepped = scale_after >= scale_before
        if not stepped:
            optimizer.zero_grad(set_to_none=True)
            state_counters["consecutive_overflow_skips"] += 1
            return {
                "status": "scaler_overflow_skip",
                "stepped": False,
                "loss": weighted_loss_val,
                "grad_norm": grad_norm,
                "scale_before": scale_before,
                "scale_after": scale_after,
                "consecutive_overflow_skips": state_counters["consecutive_overflow_skips"],
                "abort": state_counters["consecutive_overflow_skips"] >= MAX_CONSECUTIVE_OVERFLOW_SKIPS,
            }
        state_counters["consecutive_overflow_skips"] = 0
        state_counters["optimizer_steps"] += 1
        if scheduler is not None:
            scheduler.step()
            state_counters["scheduler_steps"] += 1
        return {
            "status": "ok",
            "stepped": True,
            "loss": weighted_loss_val,
            "grad_norm": grad_norm,
            "scale": scale_after,
        }

    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP_NORM))
    if not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        state_counters["non_finite_grad_events"] += 1
        return {
            "status": "non_finite_grad",
            "stepped": False,
            "loss": weighted_loss_val,
            "grad_norm": grad_norm,
            "non_finite_grad_events": state_counters["non_finite_grad_events"],
            "abort": state_counters["non_finite_grad_events"] >= MAX_NON_FINITE_GRAD_EVENTS,
        }

    optimizer.step()
    state_counters["optimizer_steps"] += 1
    if scheduler is not None:
        scheduler.step()
        state_counters["scheduler_steps"] += 1
    return {
        "status": "ok",
        "stepped": True,
        "loss": weighted_loss_val,
        "grad_norm": grad_norm,
        "scale": 1.0,
    }


def _collect_val_logits(
    model: RadDinoVisionCore,
    val_loader,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            with _amp_context(device):
                comps = model.forward_components(pixel_values)
            chunks.append(comps["logits"].detach().float().cpu())
    if not chunks:
        raise ValueError("Validation dataloader produced zero batches")
    logits = torch.cat(chunks, dim=0)
    if not bool(torch.isfinite(logits).all()):
        raise TrainingAbortedError("NON_FINITE_VAL_LOGITS: validation logits contain NaN or Inf")
    return logits


def _extract_lrs(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    out: dict[str, float] = {}
    for idx, pg in enumerate(optimizer.param_groups):
        key = str(pg.get("group_name") or f"group_{idx}")
        out[key] = float(pg["lr"])
    return out


def _run_dry_run(
    args_dict: dict[str, Any],
    model: RadDinoVisionCore,
    criterion: SourceMaskedAsymmetricLoss,
    train_records: list[dict[str, Any]],
    val_select_records: list[dict[str, Any]],
    group_counts: dict[str, Any],
    train_loader,
    out_dir: Path,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    input_hashes: dict[str, Any],
    split_hashes: dict[str, Any],
    git_info: dict[str, Any],
    batch_size: int,
    grad_accum: int,
    num_workers: int,
    dry_run_steps: int,
) -> dict[str, Any]:
    """Runs N Stage A steps + N real Stage B steps + <=32 val rows and profiles timing/memory."""
    state_counters = {
        "non_finite_loss_events": 0,
        "non_finite_grad_events": 0,
        "consecutive_overflow_skips": 0,
        "optimizer_steps": 0,
        "scheduler_steps": 0,
    }
    step_logs: list[dict[str, Any]] = []
    stage_profiles: dict[str, Any] = {}

    full_batches_per_epoch = max(1, len(train_loader))
    full_steps_per_epoch = max(1, math.ceil(full_batches_per_epoch / max(1, grad_accum)))

    def _profile_stage(stage: str, optimizer: torch.optim.Optimizer, scheduler: Any) -> dict[str, Any]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        data_times: list[float] = []
        compute_times: list[float] = []
        _enter_stage_train_mode(model, stage)

        loader_iter = iter(train_loader)
        steps_done = 0
        while steps_done < dry_run_steps:
            t_data0 = time.perf_counter()
            window: list[dict[str, Any]] = []
            while len(window) < grad_accum:
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    loader_iter = iter(train_loader)
                    batch = next(loader_iter)
                window.append(batch)
                if len(window) + steps_done * grad_accum >= len(train_loader) and len(train_loader) < grad_accum:
                    break
            data_sec = time.perf_counter() - t_data0

            t_comp0 = time.perf_counter()
            res = run_accumulation_window(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                window=window,
                device=device,
                scaler=scaler,
                scheduler=scheduler,
                state_counters=state_counters,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            comp_sec = time.perf_counter() - t_comp0

            if res.get("abort"):
                raise TrainingAbortedError(f"Dry run aborted during Stage {stage}: {res}")

            data_times.append(data_sec)
            compute_times.append(comp_sec)
            steps_done += 1

            step_logs.append({
                "stage": stage,
                "epoch": 0 if stage == "A" else STAGE_A_EPOCHS,
                "step": state_counters["optimizer_steps"],
                "dry_run_stage_step": steps_done,
                "status": res["status"],
                "loss": res.get("loss"),
                "learning_rates": _extract_lrs(optimizer),
                "grad_norm": res.get("grad_norm"),
                "scale": res.get("scale", float(scaler.get_scale()) if scaler is not None else 1.0),
                "seconds": data_sec + comp_sec,
                "data_seconds": data_sec,
                "compute_seconds": comp_sec,
            })

        used_data = data_times[2:] if len(data_times) > 2 else data_times
        used_comp = compute_times[2:] if len(compute_times) > 2 else compute_times
        avg_data = float(sum(used_data) / max(1, len(used_data)))
        avg_comp = float(sum(used_comp) / max(1, len(used_comp)))
        peak_alloc = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        peak_resv = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
        return {
            "steps_executed": dry_run_steps,
            "warmup_steps_skipped_for_timing": min(2, max(0, len(data_times) - 1)) if len(data_times) > 2 else 0,
            "data_seconds_per_step": avg_data,
            "compute_seconds_per_step": avg_comp,
            "peak_gpu_memory_allocated_bytes": peak_alloc,
            "peak_gpu_memory_reserved_bytes": peak_resv,
        }

    # Stage A
    model.set_training_stage("A")
    opt_a = build_stage_a_optimizer(model)
    stage_profiles["A"] = _profile_stage("A", opt_a, None)

    # Stage B
    model.set_training_stage("B", STAGE_B_UNFREEZE_BLOCKS)
    opt_b = build_stage_b_optimizer(model)
    sched_b = build_stage_b_scheduler(opt_b, max(dry_run_steps, STAGE_B_EPOCHS * full_steps_per_epoch))
    stage_profiles["B"] = _profile_stage("B", opt_b, sched_b)

    # Validation on at most 32 val_select rows
    val_slice = val_select_records[:DRY_RUN_VAL_MAX_ROWS]
    _, val_slice_loader, _ = build_dataloaders(
        train_records[:1],
        val_slice,
        image_size=model.image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=int(args_dict["seed"]),
    )
    t_val0 = time.perf_counter()
    val_logits = _collect_val_logits(model, val_slice_loader, device)
    val_eval = evaluate_val_select(
        val_slice, val_logits, group_counts=group_counts, allow_incomplete_slice=True,
        selection_metric=SELECTION_METRIC,
    )
    val_slice_sec = time.perf_counter() - t_val0

    t_save0 = time.perf_counter()
    dry_ckpt = _save_vision_core_atomic(model, out_dir / "vision_core_DRYRUN.pt")
    save_sec = time.perf_counter() - t_save0

    val_scale = float(len(val_select_records)) / float(max(1, len(val_slice)))
    projected_val_sec = val_slice_sec * val_scale

    for stage_key, n_epochs in (("A", STAGE_A_EPOCHS), ("B", STAGE_B_EPOCHS)):
        prof = stage_profiles[stage_key]
        step_sec = prof["data_seconds_per_step"] + prof["compute_seconds_per_step"]
        epoch_train_sec = full_steps_per_epoch * step_sec
        prof["projected_epoch_seconds"] = epoch_train_sec + projected_val_sec + save_sec
        prof["projected_stage_seconds"] = n_epochs * (epoch_train_sec + projected_val_sec + save_sec)

    dry_summary = {
        "dry_run": True,
        "dry_run_steps": int(dry_run_steps),
        "val_rows_evaluated": len(val_slice),
        "full_steps_per_epoch": full_steps_per_epoch,
        "projected_full_val_seconds": projected_val_sec,
        "checkpoint_save_seconds": save_sec,
        "stage_profiles": stage_profiles,
        "total_projected_seconds": (
            stage_profiles["A"]["projected_stage_seconds"]
            + stage_profiles["B"]["projected_stage_seconds"]
        ),
        "val_slice_eval": val_eval,
    }

    run_config_payload = {
        "dry_run": True,
        "dry_run_steps": int(dry_run_steps),
        "arguments": args_dict,
        "seed": int(args_dict["seed"]),
        "device": str(device),
        "library_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "git": git_info,
        "input_hashes": input_hashes,
        "split_hashes": split_hashes,
        "low_count": group_counts["any_low_count"],
        "low_count_flag": group_counts["low_count_flag"],
        "low_count_groups": group_counts["low_count_groups"],
        "limitations": DOCUMENTED_LIMITATIONS,
        "dry_run_profile": dry_summary,
    }
    atomic_write_json(out_dir / "run_config.json", run_config_payload)
    _write_jsonl_atomic(step_logs, out_dir / "train_vision_core_log.jsonl")

    return {
        "dry_run": True,
        "output_dir": str(out_dir),
        "dry_run_checkpoint": str(dry_ckpt),
        "dry_run_profile": dry_summary,
        "run_config_path": str(out_dir / "run_config.json"),
    }


def _make_config_signature(
    args_dict: dict[str, Any],
    backbone_id: str,
    backbone_revision: str | None,
    dropout_p: float,
    device: torch.device,
) -> dict[str, Any]:
    return {
        "seed": int(args_dict["seed"]),
        "batch_size": int(args_dict["batch_size"]),
        "grad_accum": int(args_dict["grad_accum"]),
        "stage_a_epochs": STAGE_A_EPOCHS,
        "stage_b_epochs": STAGE_B_EPOCHS,
        "stage_a_lr": STAGE_A_LR,
        "stage_b_backbone_lr": STAGE_B_BACKBONE_LR,
        "stage_b_heads_lr": STAGE_B_HEADS_LR,
        "weight_decay": WEIGHT_DECAY,
        "stage_b_unfreeze_blocks": STAGE_B_UNFREEZE_BLOCKS,
        "grad_clip": GRAD_CLIP_NORM,
        "asl_gamma_neg": ASL_GAMMA_NEG,
        "selection_metric": SELECTION_METRIC,
        "ema_decay": EMA_DECAY,
        "stage_b_llrd": STAGE_B_LLRD,
        "augmentation": TRAIN_AUGMENTATION,
        "backbone_id": str(backbone_id),
        "backbone_revision": str(backbone_revision) if backbone_revision is not None else None,
        "dropout_p": float(dropout_p),
        "device_type": device.type,
        "dry_run_steps": args_dict.get("dry_run_steps"),
    }


def run_training(
    train_jsonl: str | os.PathLike[str],
    val_jsonl: str | os.PathLike[str],
    exclude_patients_json: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    seed: int = 42,
    resume: bool = False,
    dry_run_steps: int | None = None,
    batch_size: int = 16,
    grad_accum: int = 2,
    num_workers: int = 2,
    device: str | torch.device | None = None,
    backbone: torch.nn.Module | None = None,
    backbone_id: str | None = None,
    backbone_revision: str | None = None,
    dropout_p: float = 0.2,
    scaler: torch.amp.GradScaler | None = None,
    stop_after_epoch: int | None = None,
    on_batch_loss_override: Callable[[int, int, int, torch.Tensor, dict[str, Any]], torch.Tensor] | None = None,
    deadline_unix: float | None = None,
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """
    Main Vision Core training pipeline implementing fail-closed input checks,
    patient val split, Stage A/B training, non-finite/overflow guards, resume,
    dry-run profiling, checkpoints, and `go_no_go.json` reporting.

    `deadline_unix` (Study 2): wall-clock time by which training must be finalized. Before each new epoch the
    trainer estimates its duration (last epoch x 1.15; x STAGE_B_FIRST_EPOCH_FACTOR when Stage A -> B) and, if
    it would not finish in time, stops and finalizes on the best completed epoch (recorded in go_no_go.json).
    Not part of the config signature, so a resumed run may use a new deadline.
    """
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if int(grad_accum) < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if dry_run_steps is not None and int(dry_run_steps) < 1:
        raise ValueError(f"dry_run_steps must be >= 1, got {dry_run_steps}")
    if resume and dry_run_steps is not None:
        raise ValueError("--resume cannot be combined with --dry-run-steps")

    out_dir = Path(output_dir)
    if resume:
        if not out_dir.is_dir():
            raise FileNotFoundError(f"Cannot --resume: output directory does not exist: {out_dir}")
        last_state_path = out_dir / "last_state.pt"
        if not last_state_path.is_file():
            raise FileNotFoundError(f"Cannot --resume: missing {last_state_path}")
    else:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty ({out_dir}); pass --resume to continue from last_state.pt"
            )

    # Sections 1, 2, 7 pre-model checks before loading any model.
    split_res = validate_and_split_inputs(
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        exclude_patients_json=exclude_patients_json,
        output_dir=out_dir,
        write_outputs=False,
    )
    train_records = split_res["train_records"]
    val_select_records = split_res["val_select_records"]
    val_calib_records = split_res["val_calib_records"]
    input_hashes = split_res["input_hashes"]
    split_hashes = split_res["split_hashes"]
    manifest = split_res["manifest"]

    group_counts = check_val_group_counts(val_select_records, val_calib_records)
    manifest["val_priority_group_counts"] = group_counts
    manifest["low_count"] = group_counts["any_low_count"]
    manifest["low_count_flag"] = group_counts["low_count_flag"]
    manifest["low_count_groups"] = group_counts["low_count_groups"]

    out_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        val_sel_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_select_records)
        val_cal_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_calib_records)
        val_sel_path = atomic_write_text(out_dir / "val_select.jsonl", val_sel_text)
        val_cal_path = atomic_write_text(out_dir / "val_calib.jsonl", val_cal_text)
        manifest["splits"]["val_select_jsonl"]["path"] = str(val_sel_path)
        manifest["splits"]["val_calib_jsonl"]["path"] = str(val_cal_path)
        atomic_write_json(out_dir / "data_split_manifest.json", manifest)

    resolved_device = resolve_device(device)
    _seed_everything(int(seed))
    dl_generator = torch.Generator()
    dl_generator.manual_seed(int(seed))

    model = RadDinoVisionCore(
        backbone=backbone,
        backbone_id=backbone_id,
        backbone_revision=backbone_revision,
        dropout_p=float(dropout_p),
    ).to(resolved_device)
    criterion = SourceMaskedAsymmetricLoss(gamma_neg=ASL_GAMMA_NEG)

    effective_scaler = scaler
    if effective_scaler is None and resolved_device.type == "cuda":
        effective_scaler = torch.amp.GradScaler("cuda", enabled=True)

    args_dict = {
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "exclude_patients_json": str(exclude_patients_json),
        "output_dir": str(out_dir),
        "seed": int(seed),
        "resume": bool(resume),
        "dry_run_steps": int(dry_run_steps) if dry_run_steps is not None else None,
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "num_workers": int(num_workers),
        "device": resolved_device.type,
    }
    config_signature = _make_config_signature(
        args_dict,
        model.backbone_id,
        model.backbone_revision,
        float(dropout_p),
        resolved_device,
    )
    git_info = _inspect_git_state(Path.cwd())

    train_loader, val_loader, dl_generator = build_dataloaders(
        train_records=train_records,
        val_select_records=val_select_records,
        image_size=model.image_size,
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        seed=int(seed),
        generator=dl_generator,
        augmentation=TRAIN_AUGMENTATION,
    )

    if dry_run_steps is not None:
        return _run_dry_run(
            args_dict=args_dict,
            model=model,
            criterion=criterion,
            train_records=train_records,
            val_select_records=val_select_records,
            group_counts=group_counts,
            train_loader=train_loader,
            out_dir=out_dir,
            device=resolved_device,
            scaler=effective_scaler,
            input_hashes=input_hashes,
            split_hashes=split_hashes,
            git_info=git_info,
            batch_size=int(batch_size),
            grad_accum=int(grad_accum),
            num_workers=int(num_workers),
            dry_run_steps=int(dry_run_steps),
        )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, int(grad_accum))))
    stage_b_total_steps = STAGE_B_EPOCHS * steps_per_epoch

    # Run state initialized cleanly or restored on --resume.
    start_epoch = 0
    best_score = float("-inf")
    best_epoch = -1
    best_raw_logits: torch.Tensor | None = None
    best_eval: dict[str, Any] | None = None
    epoch_metrics_history: list[dict[str, Any]] = []
    step_logs: list[dict[str, Any]] = []
    state_counters = {
        "non_finite_loss_events": 0,
        "non_finite_grad_events": 0,
        "consecutive_overflow_skips": 0,
        "optimizer_steps": 0,
        "scheduler_steps": 0,
    }
    resumed_stage_b_opt_state: dict[str, Any] | None = None
    resumed_stage_b_sched_state: dict[str, Any] | None = None
    resumed_stage_a_opt_state: dict[str, Any] | None = None
    active_stage = "A"
    ema = WeightEma(model, EMA_DECAY) if EMA_DECAY > 0 else None
    ema_ctx = (lambda: ema.applied(model)) if ema is not None else contextlib.nullcontext

    if resume:
        saved = torch.load(out_dir / "last_state.pt", map_location="cpu", weights_only=False)
        if saved.get("config_signature") != config_signature:
            raise ValueError(
                f"Cannot --resume: config mismatch.\nSaved: {saved.get('config_signature')}\nCurrent: {config_signature}"
            )
        saved_in = saved.get("input_hashes", {})
        for key in ("train_jsonl", "val_jsonl", "exclude_patients_json"):
            if saved_in.get(key, {}).get("sha256") != input_hashes[key]["sha256"]:
                raise ValueError(f"Cannot --resume: input SHA-256 changed for {key}")
        saved_sp = saved.get("split_hashes", {})
        for key in ("val_select_jsonl", "val_calib_jsonl"):
            if saved_sp.get(key, {}).get("sha256") != split_hashes[key]["sha256"]:
                raise ValueError(f"Cannot --resume: split SHA-256 changed for {key}")
            disk_split = out_dir / ("val_select.jsonl" if key == "val_select_jsonl" else "val_calib.jsonl")
            if not disk_split.is_file() or sha256_file(disk_split) != split_hashes[key]["sha256"]:
                raise ValueError(f"Cannot --resume: output dir split file tampered or missing: {disk_split}")

        model.load_state_dict(saved["model_state_dict"])
        start_epoch = int(saved["next_epoch"])
        active_stage = str(saved["stage"])
        best_score = float(saved["best_score"])
        best_epoch = int(saved["best_epoch"])
        best_raw_logits = saved.get("best_raw_logits")
        best_eval = saved.get("best_eval")
        state_counters = dict(saved["state_counters"])
        epoch_metrics_history = list(saved.get("epoch_metrics_history", []))
        step_logs = list(saved.get("step_logs", []))

        if effective_scaler is not None and saved.get("scaler_state_dict") is not None:
            effective_scaler.load_state_dict(saved["scaler_state_dict"])
        if ema is not None:
            if saved.get("ema_state") is None:
                raise ValueError("Cannot --resume: EMA is on but last_state.pt has no EMA state")
            ema.load_state_dict(saved["ema_state"])

        if active_stage == "A" and start_epoch < STAGE_A_EPOCHS:
            resumed_stage_a_opt_state = saved.get("optimizer_state_dict")
        elif active_stage == "B" and start_epoch > STAGE_A_EPOCHS:
            resumed_stage_b_opt_state = saved.get("optimizer_state_dict")
            resumed_stage_b_sched_state = saved.get("scheduler_state_dict")

        _restore_rng_states(saved["rng_states"], dl_generator)
        # Rewrite atomic log snapshots to match last completed epoch state (strips any torn epoch logs).
        _write_jsonl_atomic(epoch_metrics_history, out_dir / "epoch_metrics.jsonl")
        _write_jsonl_atomic(step_logs, out_dir / "train_vision_core_log.jsonl")

    run_config_payload = {
        "dry_run": False,
        "dry_run_steps": None,
        "arguments": args_dict,
        "seed": int(seed),
        "device": str(resolved_device),
        "library_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "git": git_info,
        "input_hashes": input_hashes,
        "split_hashes": split_hashes,
        "config_signature": config_signature,
        "low_count": group_counts["any_low_count"],
        "low_count_flag": group_counts["low_count_flag"],
        "low_count_groups": group_counts["low_count_groups"],
        "limitations": DOCUMENTED_LIMITATIONS,
    }
    atomic_write_json(out_dir / "run_config.json", run_config_payload)

    optimizer: torch.optim.Optimizer | None = None
    scheduler: Any = None

    if start_epoch < STAGE_A_EPOCHS:
        model.set_training_stage("A")
        optimizer = build_stage_a_optimizer(model)
        if resumed_stage_a_opt_state is not None:
            optimizer.load_state_dict(resumed_stage_a_opt_state)
        active_stage = "A"
    elif start_epoch < TOTAL_EPOCHS:
        model.set_training_stage("B", STAGE_B_UNFREEZE_BLOCKS)
        optimizer = build_stage_b_optimizer(model)
        scheduler = build_stage_b_scheduler(optimizer, stage_b_total_steps)
        if resumed_stage_b_opt_state is not None:
            optimizer.load_state_dict(resumed_stage_b_opt_state)
        if resumed_stage_b_sched_state is not None:
            scheduler.load_state_dict(resumed_stage_b_sched_state)
        active_stage = "B"

    deadline_stop: dict[str, Any] | None = None
    last_epoch_seconds: float | None = None
    for epoch in range(start_epoch, TOTAL_EPOCHS):
        stage = "A" if epoch < STAGE_A_EPOCHS else "B"
        if deadline_unix is not None and last_epoch_seconds is not None and best_epoch >= 0:
            prev_stage = "A" if epoch - 1 < STAGE_A_EPOCHS else "B"
            factor = STAGE_B_FIRST_EPOCH_FACTOR if (stage == "B" and prev_stage == "A") else 1.0
            needed = last_epoch_seconds * factor * DEADLINE_SAFETY
            remaining = float(deadline_unix) - float(clock())
            if remaining < needed:
                deadline_stop = {
                    "stopped_before_epoch": epoch,
                    "epochs_completed": epoch,
                    "planned_epochs": TOTAL_EPOCHS,
                    "estimated_epoch_seconds": round(needed, 1),
                    "remaining_seconds": round(remaining, 1),
                }
                LOGGER.warning("Deadline: stopping before epoch %d (needs ~%.0fs, %.0fs left); finalizing on best "
                               "epoch %d.", epoch, needed, remaining, best_epoch)
                break
        epoch_t0 = time.perf_counter()

        # Transition from Stage A -> Stage B starts strictly from end-of-Stage-A weights.
        if stage == "B" and active_stage == "A":
            model.set_training_stage("B", STAGE_B_UNFREEZE_BLOCKS)
            optimizer = build_stage_b_optimizer(model)
            scheduler = build_stage_b_scheduler(optimizer, stage_b_total_steps)
            active_stage = "B"

        assert optimizer is not None
        _enter_stage_train_mode(model, stage)

        epoch_losses: list[float] = []
        for win_idx, window in enumerate(_iter_windows(train_loader, int(grad_accum))):
            t0 = time.perf_counter()
            loss_fn_override = None
            if on_batch_loss_override is not None:
                loss_fn_override = lambda b_i, l_i, b: on_batch_loss_override(epoch, win_idx, b_i, l_i, b)

            res = run_accumulation_window(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                window=window,
                device=resolved_device,
                scaler=effective_scaler,
                scheduler=scheduler,
                state_counters=state_counters,
                batch_loss_override=loss_fn_override,
            )
            elapsed = time.perf_counter() - t0

            if res["status"] in ("non_finite_loss", "non_finite_grad", "scaler_overflow_skip", "skipped_zero_mask"):
                step_logs.append({
                    "stage": stage,
                    "epoch": epoch,
                    "step": state_counters["optimizer_steps"],
                    "event": res["status"],
                    "loss": res.get("loss"),
                    "learning_rates": _extract_lrs(optimizer),
                    "grad_norm": res.get("grad_norm"),
                    "scale": res.get("scale_after", res.get("scale", float(effective_scaler.get_scale()) if effective_scaler is not None else 1.0)),
                    "seconds": elapsed,
                })
                _write_jsonl_atomic(step_logs, out_dir / "train_vision_core_log.jsonl")
                if res.get("abort"):
                    raise TrainingAbortedError(
                        f"Training aborted at epoch {epoch} ({res['status']}): {res}"
                    )
                continue

            if ema is not None and res.get("stepped"):
                ema.update(model)
            if res.get("loss") is not None:
                epoch_losses.append(float(res["loss"]))

            opt_step = state_counters["optimizer_steps"]
            if opt_step > 0 and (opt_step % LOG_EVERY_N_STEPS == 0):
                step_logs.append({
                    "stage": stage,
                    "epoch": epoch,
                    "step": opt_step,
                    "event": "train_step",
                    "loss": float(res["loss"]),
                    "learning_rates": _extract_lrs(optimizer),
                    "grad_norm": float(res["grad_norm"]),
                    "scale": float(res.get("scale", 1.0)),
                    "seconds": elapsed,
                })
                _write_jsonl_atomic(step_logs, out_dir / "train_vision_core_log.jsonl")

        # Validation on val_select only; restores exact Stage A backbone.eval() rule afterwards.
        # With EMA, the averaged weights are validated and saved (training weights restored afterwards).
        with ema_ctx():
            val_logits = _collect_val_logits(model, val_loader, resolved_device)
            val_eval = evaluate_val_select(
                val_select_records, val_logits, group_counts=group_counts, selection_metric=SELECTION_METRIC
            )
            sel_score = float(val_eval["selection_score"])
            is_best = sel_score > best_score  # strictly higher; ties keep earlier epoch
            if is_best:
                best_score = sel_score
                best_epoch = epoch
                best_raw_logits = val_logits.clone()
                best_eval = copy.deepcopy(val_eval)
                _save_vision_core_atomic(model, out_dir / "vision_core.pt")
            _save_vision_core_atomic(model, out_dir / "vision_core_last.pt")
        (out_dir / "epoch_val_logits").mkdir(exist_ok=True)
        _atomic_torch_save(val_logits, out_dir / "epoch_val_logits" / f"epoch_{epoch:02d}.pt")

        # Ensure Stage A keeps backbone.eval() immediately after validation.
        if stage == "A":
            _enter_stage_train_mode(model, "A")

        epoch_record = {
            "epoch": epoch,
            "stage": stage,
            "optimizer_steps": state_counters["optimizer_steps"],
            "scheduler_steps": state_counters["scheduler_steps"],
            "train_loss_mean": float(sum(epoch_losses) / len(epoch_losses)) if epoch_losses else None,
            "is_best": bool(is_best),
            "best_epoch_so_far": best_epoch,
            "best_selection_score_so_far": best_score,
            **val_eval,
        }
        epoch_metrics_history.append(epoch_record)
        _write_jsonl_atomic(epoch_metrics_history, out_dir / "epoch_metrics.jsonl")
        _write_jsonl_atomic(step_logs, out_dir / "train_vision_core_log.jsonl")

        next_epoch = epoch + 1
        last_state_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": effective_scaler.state_dict() if effective_scaler is not None else None,
            "ema_state": ema.state_dict() if ema is not None else None,
            "stage": stage,
            "next_epoch": next_epoch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_raw_logits": best_raw_logits,
            "best_eval": best_eval,
            "state_counters": dict(state_counters),
            "epoch_metrics_history": epoch_metrics_history,
            "step_logs": step_logs,
            "rng_states": _capture_rng_states(dl_generator),
            "config_signature": config_signature,
            "input_hashes": input_hashes,
            "split_hashes": split_hashes,
        }
        _atomic_torch_save(last_state_payload, out_dir / "last_state.pt")
        last_epoch_seconds = time.perf_counter() - epoch_t0

        if stop_after_epoch is not None and epoch == int(stop_after_epoch):
            return {
                "interrupted": True,
                "stopped_after_epoch": epoch,
                "next_epoch": next_epoch,
                "output_dir": str(out_dir),
                "last_state_path": str(out_dir / "last_state.pt"),
                "best_epoch": best_epoch,
                "best_selection_score": best_score,
            }

    if best_raw_logits is None or best_eval is None or not (out_dir / "vision_core.pt").is_file():
        raise RuntimeError("Training completed without producing vision_core.pt")

    vision_core_sha = sha256_file(out_dir / "vision_core.pt")
    epoch_scores = [
        {"epoch": int(rec["epoch"]), "stage": rec["stage"], "selection_score": float(rec["selection_score"])}
        for rec in epoch_metrics_history
    ]
    go_no_go = build_go_no_go_report(
        val_select_records=val_select_records,
        best_raw_logits=best_raw_logits,
        best_eval=best_eval,
        epoch_scores=epoch_scores,
        selected_epoch=best_epoch,
        vision_core_sha256=vision_core_sha,
        input_hashes=input_hashes,
        split_hashes=split_hashes,
        bootstrap_seed=int(seed),
        n_bootstrap=1000,
    )
    go_no_go["training_schedule"] = {
        "planned_epochs": TOTAL_EPOCHS,
        "epochs_completed": len(epoch_metrics_history),
        "truncated_by_deadline": deadline_stop is not None,
        "deadline_stop": deadline_stop,
    }
    atomic_write_json(out_dir / "go_no_go.json", go_no_go)

    return {
        "interrupted": False,
        "output_dir": str(out_dir),
        "vision_core_path": str(out_dir / "vision_core.pt"),
        "vision_core_last_path": str(out_dir / "vision_core_last.pt"),
        "go_no_go_path": str(out_dir / "go_no_go.json"),
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "state_counters": state_counters,
        "epoch_metrics": epoch_metrics_history,
        "go_no_go": go_no_go,
        "deadline_stop": deadline_stop,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ChestXStudio-VLM Vision Core trainer."
    )
    parser.add_argument("--train-jsonl", required=True, help="Path to training JSONL built with --vision-cache")
    parser.add_argument("--val-jsonl", required=True, help="Path to validation JSONL built with --vision-cache")
    parser.add_argument("--exclude-patients-json", required=True, help="Path to heldout_patient_ids.json")
    parser.add_argument("--output-dir", required=True, help="Output directory for checkpoints and reports")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--resume", action="store_true", help="Resume from last_state.pt in --output-dir")
    parser.add_argument("--dry-run-steps", type=int, default=None, help="Run N Stage A and N Stage B profiling steps")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (default: 2)")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (default: 2)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Compute device")
    parser.add_argument("--stage-a-epochs", type=int, default=None, help="Stage A epochs (default 2)")
    parser.add_argument("--stage-b-epochs", type=int, default=None, help="Stage B epochs (default 8)")
    parser.add_argument("--stage-b-backbone-lr", type=float, default=None, help="Stage B backbone LR (default 2e-5)")
    parser.add_argument("--asl-gamma-neg", type=float, default=None, help="ASL gamma_neg (default 4)")
    parser.add_argument("--selection-metric", default=None, choices=list(SELECTION_METRICS),
                        help="Epoch-selection AUROC: pooled (default) or source_stratified")
    parser.add_argument("--ema-decay", type=float, default=None, help="EMA of weights (default 0 = off)")
    parser.add_argument("--stage-b-llrd", type=float, default=None, help="Layer-wise LR decay in Stage B (default 1)")
    parser.add_argument("--augmentation", default=None, choices=["v31", "mild"], help="Training augmentation")
    parser.add_argument("--deadline-unix", type=float, default=None,
                        help="Finalize on the best completed epoch rather than start an epoch that would end after "
                             "this Unix time (seconds).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args(argv)
    try:
        effective = configure_schedule(
            stage_a_epochs=args.stage_a_epochs,
            stage_b_epochs=args.stage_b_epochs,
            stage_b_backbone_lr=args.stage_b_backbone_lr,
            asl_gamma_neg=args.asl_gamma_neg,
            selection_metric=args.selection_metric,
            ema_decay=args.ema_decay,
            stage_b_llrd=args.stage_b_llrd,
            augmentation=args.augmentation,
        )
        LOGGER.info("Effective schedule: %s", effective)
        res = run_training(
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            exclude_patients_json=args.exclude_patients_json,
            output_dir=args.output_dir,
            seed=args.seed,
            resume=args.resume,
            dry_run_steps=args.dry_run_steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            num_workers=args.num_workers,
            device=args.device,
            deadline_unix=args.deadline_unix,
        )
        LOGGER.info("Finished successfully: %s", {k: v for k, v in res.items() if k not in ("epoch_metrics", "go_no_go")})
        return 0
    except Exception as exc:
        LOGGER.error("Trainer failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
