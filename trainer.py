"""
trainer.py — Training loop + evaluation with per-step VRAM and throughput tracking.
"""

import time
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Optional

from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler


# ---------------------------------------------------------------------------
# VRAM helpers
# ---------------------------------------------------------------------------


def reset_vram_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def current_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    return 0.0


def peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkResult:
    model_name: str
    # training
    train_accuracy: float = 0.0
    train_loss: float = 0.0
    train_speed_imgs_s: float = 0.0  # images/sec averaged over all epochs
    train_vram_peak_mb: float = 0.0  # peak VRAM during training
    train_vram_idle_mb: float = 0.0  # VRAM right after model loaded
    # inference
    test_accuracy: float = 0.0
    test_loss: float = 0.0
    infer_speed_imgs_s: float = 0.0
    infer_vram_peak_mb: float = 0.0
    export_test_accuracy: float = 0.0
    export_test_loss: float = 0.0
    export_infer_speed_imgs_s: float = 0.0
    export_infer_vram_idle_mb: float = 0.0
    export_infer_vram_peak_mb: float = 0.0
    # model stats
    param_count: int = 0
    model_size_mb: float = 0.0
    model_size_quantized_mb: float = 0.0
    epochs: int = 0
    per_epoch_train_acc: list = field(default_factory=list)
    per_epoch_test_acc: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Core trainer
# ---------------------------------------------------------------------------


def train_and_evaluate(
    model: nn.Module,
    train_loader,
    test_loader,
    result: BenchmarkResult,
    epochs: int = 5,
    lr: float = 3e-4,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = True,
) -> BenchmarkResult:

    model = model.to(device)

    # Record idle VRAM (model loaded, no forward pass yet)
    result.train_vram_idle_mb = current_vram_mb()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    reset_vram_peak()

    total_imgs = 0
    total_train_time = 0.0
    total_train_loss = 0.0
    total_train_correct = 0
    total_train_samples = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_samples = 0

        t0 = time.perf_counter()
        for imgs, labels in train_loader:
            imgs, labels = (
                imgs.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            optimizer.zero_grad(set_to_none=True)

            _amp_enabled = use_amp and device.type == "cuda"
            with autocast("cuda", enabled=_amp_enabled):
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = imgs.size(0)
            epoch_loss += loss.item() * bs
            epoch_correct += (logits.argmax(1) == labels).sum().item()
            epoch_samples += bs

        dt = time.perf_counter() - t0
        total_train_time += dt
        total_imgs += epoch_samples
        total_train_loss += epoch_loss
        total_train_correct += epoch_correct
        total_train_samples += epoch_samples

        epoch_acc = epoch_correct / epoch_samples * 100
        result.per_epoch_train_acc.append(epoch_acc)

        # quick test pass each epoch
        ep_test_acc, _, _ = _evaluate(model, test_loader, criterion, device, use_amp)
        result.per_epoch_test_acc.append(ep_test_acc)

        print(
            f"  [{result.model_name}] Epoch {epoch}/{epochs}  "
            f"train_acc={epoch_acc:.2f}%  test_acc={ep_test_acc:.2f}%  "
            f"speed={epoch_samples / dt:.0f} img/s  "
            f"peak_vram={peak_vram_mb():.1f} MB"
        )

    result.train_vram_peak_mb = peak_vram_mb()
    result.train_speed_imgs_s = total_imgs / total_train_time
    result.train_loss = total_train_loss / total_train_samples
    result.train_accuracy = total_train_correct / total_train_samples * 100
    result.epochs = epochs

    # ---- Inference benchmark -----------------------------------------------
    reset_vram_peak()
    test_acc, test_loss, infer_speed = _evaluate(
        model, test_loader, criterion, device, use_amp, timed=True
    )
    result.test_accuracy = test_acc
    result.test_loss = test_loss
    result.infer_speed_imgs_s = infer_speed
    result.infer_vram_peak_mb = peak_vram_mb()

    return result


def _evaluate(model, loader, criterion, device, use_amp, timed=False):
    model.eval()
    correct = 0
    total_loss = 0.0
    n = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = (
                imgs.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            with autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(imgs)
                loss = criterion(logits, labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total_loss += loss.item() * imgs.size(0)
            n += imgs.size(0)

    dt = time.perf_counter() - t0
    acc = correct / n * 100
    avg_loss = total_loss / n
    speed = n / dt if timed else 0.0
    return acc, avg_loss, speed


def benchmark_exported_model(
    model: nn.Module,
    loader,
    device: torch.device,
    use_amp: bool = True,
) -> tuple[float, float, float, float, float]:
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    idle_vram_mb = current_vram_mb()
    accuracy, loss, speed = _evaluate(
        model, loader, criterion, device, use_amp, timed=True
    )
    peak_vram = peak_vram_mb()
    return accuracy, loss, speed, idle_vram_mb, peak_vram
