"""
generate.py — Run inference on a single image using a saved FP16 or BitNet model.

Usage:
    # FP16 model (standard state_dict):
    python generate.py --model checkpoints/fp16_model.pt --image path/to/digit.png

    # BitNet quantized checkpoint:
    python generate.py --model checkpoints/bitnet_quantized.pt --image path/to/digit.png

The image can be:
  - Any PNG/JPG of a handwritten digit (28×28 or any size, will be resized)
  - A raw MNIST-style grayscale image
  - Multi-channel images are converted to grayscale automatically
"""

import argparse
import statistics
import sys
import time
from typing import Any, cast

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps

from models import build_fp16_model, has_packed_bitnet_cuda, load_bitnet_quantized


LABELS = [str(i) for i in range(10)]

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
)


def load_model(path: str, device: torch.device):
    """Auto-detect checkpoint type and load the right model."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and checkpoint.get("type") == "bitnet_quantized":
        print(f"  Detected: BitNet 1.58-bit quantized checkpoint")
        model = load_bitnet_quantized(path, device=str(device))
        model_type = "BitNet 1.58b"
    else:
        print(f"  Detected: FP16 (standard state_dict) checkpoint")
        model = build_fp16_model()
        model.load_state_dict(checkpoint)
        model = model.to(device)
        model_type = "FP16"

    model.eval()
    return model, model_type


def load_image(path: str) -> torch.Tensor:
    """
    Load an image file and convert to a normalized 1×1×28×28 tensor
    matching the MNIST preprocessing used during training.
    """
    img = Image.open(path)

    # Convert to grayscale
    grayscale_img = img.convert("L")

    # MNIST digits are white-on-black. If this image is black-on-white
    # (typical for photos of handwritten digits), invert it.
    histogram = grayscale_img.histogram()
    mean_pixel = sum(value * count for value, count in enumerate(histogram)) / (
        grayscale_img.width * grayscale_img.height
    )
    if mean_pixel > 127:
        grayscale_img = ImageOps.invert(grayscale_img)

    tensor = cast(torch.Tensor, TRANSFORM(grayscale_img))  # [1, 28, 28]
    return tensor.unsqueeze(0)  # [1, 1, 28, 28]


def predict(model: Any, tensor: torch.Tensor, device: torch.device):
    tensor = tensor.to(device)
    with torch.no_grad():
        logits = model(tensor)  # [1, 10]
        probs = F.softmax(logits, dim=-1)[0]  # [10]
        top5 = probs.topk(5)

    predicted = top5.indices[0].item()
    confidence = top5.values[0].item() * 100

    return predicted, confidence, top5


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def current_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device) / 1e6
    return 0.0


def benchmark_prediction(
    model: Any,
    tensor: torch.Tensor,
    device: torch.device,
    warmup_runs: int,
    benchmark_runs: int,
):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)

    predicted = confidence = top5 = None
    warmup_started_at = time.perf_counter()
    for _ in range(max(warmup_runs, 1)):
        predicted, confidence, top5 = predict(model, tensor, device)
    synchronize(device)
    warmup_ms = (time.perf_counter() - warmup_started_at) * 1000.0

    latencies_ms = []
    for _ in range(max(benchmark_runs, 1)):
        started_at = time.perf_counter()
        predicted, confidence, top5 = predict(model, tensor, device)
        synchronize(device)
        latencies_ms.append((time.perf_counter() - started_at) * 1000.0)

    memory_mb = current_memory_mb(device)
    peak_memory_mb = (
        torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
    )

    return {
        "predicted": predicted,
        "confidence": confidence,
        "top5": top5,
        "warmup_ms": warmup_ms,
        "mean_latency_ms": statistics.fmean(latencies_ms),
        "median_latency_ms": statistics.median(latencies_ms),
        "benchmark_runs": len(latencies_ms),
        "infer_memory_mb": memory_mb,
        "peak_memory_mb": peak_memory_mb,
    }


def print_result(predicted, confidence, top5, model_type, image_path):
    print()
    print("┌───────────────────────────────────────────────┐")
    print(f"│  Model    : {model_type:<34}│")
    print(f"│  Image    : {str(image_path)[-29:]:<34}│")
    print("├───────────────────────────────────────────────┤")
    print(
        f"│  Prediction : \033[1m\033[92m{predicted}\033[0m  ({confidence:.1f}% confidence)           │"
    )
    print("├───────────────────────────────────────────────┤")
    print("│  Top-5 probabilities:                         │")
    for i in range(5):
        digit = top5.indices[i].item()
        prob = top5.values[i].item() * 100
        bar = "█" * int(prob / 5) + "░" * (20 - int(prob / 5))
        print(f"│    {digit}  {bar}  {prob:5.1f}%            │")
    print("└───────────────────────────────────────────────┘")
    print()


def print_runtime_stats(
    model_format: str,
    load_memory_mb: float,
    warmup_ms: float,
    mean_latency_ms: float,
    median_latency_ms: float,
    benchmark_runs: int,
    infer_memory_mb: float,
    peak_memory_mb: float,
):
    print("  Runtime:")
    print(f"    Model format : {model_format}")
    print(f"    Model memory : {load_memory_mb:.1f} MB")
    print(f"    Warmup time  : {warmup_ms:.2f} ms")
    print(f"    Mean latency : {mean_latency_ms:.2f} ms ({benchmark_runs} runs)")
    print(f"    Median       : {median_latency_ms:.2f} ms")
    print(f"    Infer memory : {infer_memory_mb:.1f} MB")
    print(f"    Peak memory  : {peak_memory_mb:.1f} MB")
    print()


def parse_args():
    p = argparse.ArgumentParser(description="MNIST digit inference — FP16 or BitNet")
    p.add_argument("--model", required=True, help="path to saved model checkpoint")
    p.add_argument("--image", required=True, help="path to input image (PNG/JPG)")
    p.add_argument("--cpu", action="store_true", help="force CPU")
    p.add_argument("--warmup-runs", type=int, default=3, help="number of warmup runs")
    p.add_argument(
        "--benchmark-runs", type=int, default=10, help="number of timed runs"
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

    print()
    print("  MNIST Digit Recognizer")
    print("  " + "─" * 40)
    print(f"  Device : {device}")
    if device.type == "cuda":
        packed_status = "available" if has_packed_bitnet_cuda() else "unavailable"
        print(f"  Kernel : packed BitNet CUDA {packed_status}")

    # Load model
    try:
        model, model_type = load_model(args.model, device)
    except FileNotFoundError:
        print(f"\n  ✗ Model file not found: {args.model}")
        sys.exit(1)

    load_memory_mb = current_memory_mb(device)

    # Load image
    try:
        tensor = load_image(args.image)
    except FileNotFoundError:
        print(f"\n  ✗ Image file not found: {args.image}")
        sys.exit(1)
    except Exception as e:
        print(f"\n  ✗ Failed to load image: {e}")
        sys.exit(1)

    print(f"  Image  : {args.image}  →  28×28 grayscale")

    # Predict
    metrics = benchmark_prediction(
        model,
        tensor,
        device,
        warmup_runs=args.warmup_runs,
        benchmark_runs=args.benchmark_runs,
    )
    model_format = (
        "packed ternary CUDA inference"
        if model_type == "BitNet 1.58b"
        and device.type == "cuda"
        and has_packed_bitnet_cuda()
        else "dense runtime"
    )
    print_runtime_stats(
        model_format,
        load_memory_mb,
        metrics["warmup_ms"],
        metrics["mean_latency_ms"],
        metrics["median_latency_ms"],
        metrics["benchmark_runs"],
        metrics["infer_memory_mb"],
        metrics["peak_memory_mb"],
    )
    print_result(
        metrics["predicted"],
        metrics["confidence"],
        metrics["top5"],
        model_type,
        args.image,
    )


if __name__ == "__main__":
    main()
