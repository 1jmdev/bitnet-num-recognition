"""
main.py — Entry point for the FP16 vs 1.58-bit BitNet benchmark on MNIST.

Usage:
    python main.py                    # defaults: 5 epochs, batch 512
    python main.py --epochs 10 --batch_size 256
    python main.py --cpu              # force CPU (slow but works without a GPU)
"""

import argparse
import os

import torch

from dataset import get_dataloaders
from models import (
    build_bitnet_model,
    build_fp16_model,
    choose_bitnet_config_for_param_ratio,
    choose_bitnet_config_for_size,
    config_param_count,
    count_params,
    default_model_config,
    load_bitnet_quantized,
    load_fp16_checkpoint,
    model_size_mb,
    save_bitnet_quantized,
    save_fp16_checkpoint,
    scale_model_config,
)
from trainer import BenchmarkResult, benchmark_exported_model, train_and_evaluate
from report import print_report, save_json


def parse_args():
    p = argparse.ArgumentParser(description="FP16 vs 1.58-bit BitNet benchmark — MNIST")
    p.add_argument("--epochs", type=int, default=5, help="training epochs per model")
    p.add_argument("--batch_size", type=int, default=512, help="mini-batch size")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--cpu", action="store_true", help="force CPU execution")
    p.add_argument(
        "--no_amp", action="store_true", help="disable automatic mixed precision"
    )
    p.add_argument("--output", type=str, default="results.json")
    p.add_argument(
        "--save_dir",
        type=str,
        default="checkpoints",
        help="directory to save trained models",
    )
    p.add_argument(
        "--bitnet-width-multiplier",
        type=float,
        default=0.0,
        help="override BitNet width multiplier; 0 uses automatic size matching",
    )
    p.add_argument(
        "--bitnet-match",
        choices=("speed", "size"),
        default="speed",
        help="auto-scaling target for BitNet when width multiplier is not set",
    )
    return p.parse_args()


def main():
    args = parse_args()

    device = (
        torch.device("cpu")
        if args.cpu
        else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
    )
    use_amp = not args.no_amp

    print()
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║           FP16  vs  1.58-bit BitNet  —  MNIST Benchmark              ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print(
        f"  Device      : {device}  {'(AMP enabled)' if use_amp and device.type == 'cuda' else ''}"
    )
    print(f"  Epochs      : {args.epochs}")
    print(f"  Batch size  : {args.batch_size}")
    print()

    if device.type == "cpu":
        print(
            "  ⚠  Running on CPU — VRAM stats will be 0, but speed/accuracy ratios are valid."
        )
        print()
    else:
        print("  Inference   : exported checkpoints are benchmarked after training")
        print()

    # -- Data ----------------------------------------------------------------
    print("  Loading MNIST …")
    train_loader, test_loader = get_dataloaders(batch_size=args.batch_size)
    print(f"  Train batches: {len(train_loader)}   Test batches: {len(test_loader)}")
    print()

    fp16_config = default_model_config()
    fp16_model = build_fp16_model(fp16_config)
    fp16_dense_size_mb = model_size_mb(fp16_model, quantized=False)
    fp16_param_count = config_param_count(fp16_config)
    if args.bitnet_width_multiplier > 0:
        bitnet_config = scale_model_config(fp16_config, args.bitnet_width_multiplier)
        bitnet_scaling_note = f"manual {args.bitnet_width_multiplier:.2f}x width"
    elif args.bitnet_match == "size":
        bitnet_config = choose_bitnet_config_for_size(fp16_dense_size_mb, fp16_config)
        bitnet_scaling_note = "auto size-matched to FP16 checkpoint"
    else:
        bitnet_config = choose_bitnet_config_for_param_ratio(
            fp16_config, max_param_ratio=2.0
        )
        bitnet_scaling_note = "auto speed-balanced (<=2.0x FP16 params)"

    print(f"  FP16 shape  : {list(fp16_config.hidden_dims)}")
    print(f"  BitNet shape: {list(bitnet_config.hidden_dims)}  ({bitnet_scaling_note})")
    print(f"  FP16 params : {fp16_param_count:,}")
    print(f"  BitNet params: {config_param_count(bitnet_config):,}")
    print()

    # =========================================================================
    #  FP16 model
    # =========================================================================
    print("━" * 72)
    print("  [1/2]  Training FP16 model …")
    print("━" * 72)

    # Weights stay in FP32; AMP autocast handles FP16 compute automatically.
    # Manually casting to .half() breaks GradScaler ("cannot unscale FP16 grads").

    fp16_result = BenchmarkResult(
        model_name="FP16",
        param_count=count_params(fp16_model),
        model_size_mb=model_size_mb(fp16_model, quantized=False),
        model_size_quantized_mb=model_size_mb(fp16_model, quantized=False),
    )

    train_and_evaluate(
        fp16_model,
        train_loader,
        test_loader,
        fp16_result,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        use_amp=use_amp,
    )

    # Save FP16 model
    os.makedirs(args.save_dir, exist_ok=True)
    fp16_path = os.path.join(args.save_dir, "fp16_model.pt")
    save_fp16_checkpoint(fp16_model, fp16_path)
    fp16_checkpoint_mb = os.path.getsize(fp16_path) / 1e6
    fp16_result.model_size_mb = fp16_checkpoint_mb
    fp16_result.model_size_quantized_mb = fp16_checkpoint_mb
    print(f"  FP16 model saved → {fp16_path}")

    # =========================================================================
    #  1.58-bit BitNet model
    # =========================================================================
    print()
    print("━" * 72)
    print("  [2/2]  Training 1.58-bit BitNet model …")
    print("━" * 72)

    # Free fp16 model from GPU before loading bitnet
    del fp16_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bitnet_model = build_bitnet_model(bitnet_config)
    # Latent weights stay FP32; AMP handles FP16 compute. GradScaler requires FP32 params.

    bitnet_result = BenchmarkResult(
        model_name="BitNet 1.58b",
        param_count=count_params(bitnet_model),
        model_size_mb=model_size_mb(bitnet_model, quantized=False),
        model_size_quantized_mb=model_size_mb(bitnet_model, quantized=True),
    )

    train_and_evaluate(
        bitnet_model,
        train_loader,
        test_loader,
        bitnet_result,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        use_amp=use_amp,
    )

    # Save BitNet as quantized checkpoint (int8 weights, no latent FP32)
    bitnet_path = os.path.join(args.save_dir, "bitnet_quantized.pt")
    save_bitnet_quantized(bitnet_model, bitnet_path)
    bitnet_result.model_size_quantized_mb = os.path.getsize(bitnet_path) / 1e6

    print()
    print("━" * 72)
    print("  Benchmarking exported inference checkpoints …")
    print("━" * 72)

    fp16_export_model = load_fp16_checkpoint(fp16_path, device="cpu")
    (
        fp16_result.export_test_accuracy,
        fp16_result.export_test_loss,
        fp16_result.export_infer_speed_imgs_s,
        fp16_result.export_infer_vram_idle_mb,
        fp16_result.export_infer_vram_peak_mb,
    ) = benchmark_exported_model(
        fp16_export_model, test_loader, device=device, use_amp=use_amp
    )

    bitnet_export_model = load_bitnet_quantized(bitnet_path, device="cpu")
    (
        bitnet_result.export_test_accuracy,
        bitnet_result.export_test_loss,
        bitnet_result.export_infer_speed_imgs_s,
        bitnet_result.export_infer_vram_idle_mb,
        bitnet_result.export_infer_vram_peak_mb,
    ) = benchmark_exported_model(
        bitnet_export_model, test_loader, device=device, use_amp=False
    )

    print(
        f"  [FP16 export] acc={fp16_result.export_test_accuracy:.2f}%  "
        f"speed={fp16_result.export_infer_speed_imgs_s:.0f} img/s  "
        f"idle_vram={fp16_result.export_infer_vram_idle_mb:.1f} MB  "
        f"peak_vram={fp16_result.export_infer_vram_peak_mb:.1f} MB"
    )
    print(
        f"  [BitNet export] acc={bitnet_result.export_test_accuracy:.2f}%  "
        f"speed={bitnet_result.export_infer_speed_imgs_s:.0f} img/s  "
        f"idle_vram={bitnet_result.export_infer_vram_idle_mb:.1f} MB  "
        f"peak_vram={bitnet_result.export_infer_vram_peak_mb:.1f} MB"
    )

    del bitnet_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    #  Report
    # =========================================================================
    print_report(fp16_result, bitnet_result)
    save_json(fp16_result, bitnet_result, path=args.output)


if __name__ == "__main__":
    main()
