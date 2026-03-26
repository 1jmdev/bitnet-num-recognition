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
import sys
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps

from models import build_fp16_model, load_bitnet_quantized


LABELS = [str(i) for i in range(10)]

TRANSFORM = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


def load_model(path: str, device: torch.device):
    """Auto-detect checkpoint type and load the right model."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and checkpoint.get("type") == "bitnet_quantized":
        print(f"  Detected: BitNet 1.58-bit quantized checkpoint")
        model = load_bitnet_quantized(path, device=device)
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
    img = img.convert("L")

    # MNIST digits are white-on-black. If this image is black-on-white
    # (typical for photos of handwritten digits), invert it.
    mean_pixel = sum(img.getdata()) / (img.width * img.height)
    if mean_pixel > 127:
        img = ImageOps.invert(img)

    tensor = TRANSFORM(img)          # [1, 28, 28]
    return tensor.unsqueeze(0)       # [1, 1, 28, 28]


def predict(model, tensor: torch.Tensor, device: torch.device):
    tensor = tensor.to(device)
    with torch.no_grad():
        logits = model(tensor)                       # [1, 10]
        probs  = F.softmax(logits, dim=-1)[0]        # [10]
        top5   = probs.topk(5)

    predicted = top5.indices[0].item()
    confidence = top5.values[0].item() * 100

    return predicted, confidence, top5


def print_result(predicted, confidence, top5, model_type, image_path):
    print()
    print("┌───────────────────────────────────────────────┐")
    print(f"│  Model    : {model_type:<34}│")
    print(f"│  Image    : {str(image_path)[-29:]:<34}│")
    print("├───────────────────────────────────────────────┤")
    print(f"│  Prediction : \033[1m\033[92m{predicted}\033[0m  ({confidence:.1f}% confidence)           │")
    print("├───────────────────────────────────────────────┤")
    print("│  Top-5 probabilities:                         │")
    for i in range(5):
        digit = top5.indices[i].item()
        prob  = top5.values[i].item() * 100
        bar   = "█" * int(prob / 5) + "░" * (20 - int(prob / 5))
        print(f"│    {digit}  {bar}  {prob:5.1f}%            │")
    print("└───────────────────────────────────────────────┘")
    print()


def parse_args():
    p = argparse.ArgumentParser(description="MNIST digit inference — FP16 or BitNet")
    p.add_argument("--model", required=True, help="path to saved model checkpoint")
    p.add_argument("--image", required=True, help="path to input image (PNG/JPG)")
    p.add_argument("--cpu",  action="store_true", help="force CPU")
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device("cpu") if args.cpu else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )

    print()
    print("  MNIST Digit Recognizer")
    print("  " + "─" * 40)
    print(f"  Device : {device}")

    # Load model
    try:
        model, model_type = load_model(args.model, device)
    except FileNotFoundError:
        print(f"\n  ✗ Model file not found: {args.model}")
        sys.exit(1)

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
    predicted, confidence, top5 = predict(model, tensor, device)
    print_result(predicted, confidence, top5, model_type, args.image)


if __name__ == "__main__":
    main()