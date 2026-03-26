"""
report.py — Pretty-print benchmark results and save to JSON.
"""

import json
import os
from dataclasses import asdict
from trainer import BenchmarkResult


_SEP = "─" * 72
_SEP2 = "═" * 72


def _bar(value, max_val, width=30, fill="█", empty="░"):
    filled = int(round(value / max_val * width)) if max_val > 0 else 0
    return fill * filled + empty * (width - filled)


def _delta(a, b, higher_is_better=True, unit=""):
    diff = a - b
    symbol = (
        ("▲" if diff > 0 else "▼") if higher_is_better else ("▼" if diff > 0 else "▲")
    )
    color = "\033[92m" if (diff > 0) == higher_is_better else "\033[91m"
    reset = "\033[0m"
    return f"{color}{symbol}{abs(diff):.2f}{unit}{reset}"


def print_report(fp16: BenchmarkResult, bitnet: BenchmarkResult):
    print()
    print("\033[1m" + _SEP2 + "\033[0m")
    print("\033[1m  BENCHMARK RESULTS: FP16  vs  1.58-bit BitNet  (MNIST)\033[0m")
    print("\033[1m" + _SEP2 + "\033[0m")

    # ---- Model size ---------------------------------------------------------
    print("\n\033[1m  MODEL SIZE\033[0m")
    print(_SEP)
    max_mb = max(fp16.model_size_mb, bitnet.model_size_quantized_mb) * 1.1
    # FP16: show dense checkpoint size; BitNet: show packed exported checkpoint size.
    for r, size_mb, note in [
        (fp16, fp16.model_size_mb, "dense checkpoint / dense runtime"),
        (
            bitnet,
            bitnet.model_size_quantized_mb,
            "packed ternary checkpoint / packed runtime",
        ),
    ]:
        label = f"  {r.model_name:<18}"
        bar = _bar(size_mb, max_mb)
        print(
            f"{label}  {bar}  {size_mb:>7.2f} MB   ({r.param_count:,} params)  [{note}]"
        )

    print()
    ratio = fp16.model_size_mb / bitnet.model_size_quantized_mb
    print(
        f"  Exported checkpoint compression:  {ratio:.2f}× smaller with BitNet quantization"
    )

    # ---- Training -----------------------------------------------------------
    print("\n\033[1m  TRAINING\033[0m")
    print(_SEP)
    rows = [
        ("Train Accuracy", fp16.train_accuracy, bitnet.train_accuracy, "%", True),
        ("Train Loss", fp16.train_loss, bitnet.train_loss, "", False),
        (
            "Train Speed",
            fp16.train_speed_imgs_s,
            bitnet.train_speed_imgs_s,
            "img/s",
            True,
        ),
        (
            "Train VRAM Idle",
            fp16.train_vram_idle_mb,
            bitnet.train_vram_idle_mb,
            "MB",
            False,
        ),
        (
            "Train VRAM Peak",
            fp16.train_vram_peak_mb,
            bitnet.train_vram_peak_mb,
            "MB",
            False,
        ),
    ]
    _print_table(rows)

    # ---- Inference ----------------------------------------------------------
    print("\n\033[1m  EXPORTED INFERENCE\033[0m")
    print(_SEP)
    rows = [
        (
            "Test Accuracy",
            fp16.export_test_accuracy,
            bitnet.export_test_accuracy,
            "%",
            True,
        ),
        ("Test Loss", fp16.export_test_loss, bitnet.export_test_loss, "", False),
        (
            "Infer Speed",
            fp16.export_infer_speed_imgs_s,
            bitnet.export_infer_speed_imgs_s,
            "img/s",
            True,
        ),
        (
            "Infer VRAM Idle",
            fp16.export_infer_vram_idle_mb,
            bitnet.export_infer_vram_idle_mb,
            "MB",
            False,
        ),
        (
            "Infer VRAM Peak",
            fp16.export_infer_vram_peak_mb,
            bitnet.export_infer_vram_peak_mb,
            "MB",
            False,
        ),
    ]
    _print_table(rows)

    print()
    print("  Notes:")
    print("    FP16 training/inference uses dense weights.")
    print("    BitNet training uses dense latent weights with STE quantization.")
    print(
        "    BitNet exported inference uses packed ternary weights with the CUDA packed linear kernel."
    )

    # ---- Per-epoch curves ---------------------------------------------------
    print("\n\033[1m  PER-EPOCH TEST ACCURACY\033[0m")
    print(_SEP)
    print(f"  {'Epoch':<6}  {'FP16':>8}  {'BitNet':>8}")
    for i, (f, b) in enumerate(
        zip(fp16.per_epoch_test_acc, bitnet.per_epoch_test_acc), 1
    ):
        fp_bar = _bar(f, 100, width=20)
        bn_bar = _bar(b, 100, width=20)
        print(f"  {i:<6}  {f:>6.2f}%  {fp_bar}   {b:>6.2f}%  {bn_bar}")

    # ---- Summary ------------------------------------------------------------
    print()
    print("\033[1m" + _SEP2 + "\033[0m")
    print("\033[1m  SUMMARY\033[0m")
    print(_SEP2)
    acc_diff = abs(fp16.export_test_accuracy - bitnet.export_test_accuracy)
    vram_saved = fp16.train_vram_peak_mb - bitnet.train_vram_peak_mb
    speed_gain = (
        bitnet.export_infer_speed_imgs_s / fp16.export_infer_speed_imgs_s
        if fp16.export_infer_speed_imgs_s > 0
        else 0
    )
    size_ratio = fp16.model_size_mb / bitnet.model_size_quantized_mb
    export_vram_saved = (
        fp16.export_infer_vram_peak_mb - bitnet.export_infer_vram_peak_mb
    )

    print(f"  Accuracy gap       : {acc_diff:.3f}%")
    print(
        f"  VRAM saved (train) : {vram_saved:.1f} MB  ({'BitNet wins' if vram_saved > 0 else 'FP16 wins'})"
    )
    print(
        f"  VRAM saved (infer) : {export_vram_saved:.1f} MB  ({'BitNet wins' if export_vram_saved > 0 else 'FP16 wins'})"
    )
    print(f"  Infer speed ratio  : {speed_gain:.2f}×  (BitNet export vs FP16 export)")
    print(f"  Quantized size     : {size_ratio:.2f}× smaller")
    print(_SEP2)
    print()


def _print_table(rows):
    fp16_vals = [r[1] for r in rows]
    bitnet_vals = [r[2] for r in rows]
    print(f"  {'Metric':<22}  {'FP16':>12}  {'BitNet':>12}  {'Δ BitNet':>14}")
    print("  " + "─" * 68)
    for name, fp_val, bn_val, unit, higher_is_better in rows:
        d = _delta(bn_val, fp_val, higher_is_better=higher_is_better, unit=unit)
        print(f"  {name:<22}  {fp_val:>10.2f}{unit}  {bn_val:>10.2f}{unit}  {d:>14}")


def save_json(fp16: BenchmarkResult, bitnet: BenchmarkResult, path="results.json"):
    data = {
        "fp16": asdict(fp16),
        "bitnet": asdict(bitnet),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Results saved → {os.path.abspath(path)}")
