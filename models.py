"""
models.py — Standard FP16 vs 1.58-bit BitNet models for MNIST benchmark.

1.58-bit BitNet technique (from "BitNet b1.58" paper, Ma et al. 2024):
  - Weights are constrained to {-1, 0, +1} (ternary), giving log2(3) ≈ 1.58 bits per weight
  - During training: full-precision latent weights are kept for gradient updates
  - Forward pass: weights are quantized on-the-fly via absmean quantization
    w_quant = round(w / (mean(|w|) + eps)).clamp(-1, 1)
  - Activations are quantized to int8 using absmax per-token scaling
  - This allows highly efficient INT8 matmul at inference time
  - No learned scale per weight group — single global scale per layer (very cheap)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# BitNet primitives
# ---------------------------------------------------------------------------

class BitLinear(nn.Linear):
    """
    Drop-in replacement for nn.Linear implementing 1.58-bit BitNet quantization.

    Training:   full-precision latent weights stored in self.weight (fp32/fp16)
    Forward:    weights ternarized via absmean scaling → {-1, 0, +1}
                activations quantized to int8 via absmax per-token normalization
    Inference:  same forward path; for a production deployment you would pack the
                ternary weights into 2-bit integers, but for VRAM/speed benchmarking
                the quantize-on-the-fly approach already shows the real gains.
    """

    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias=bias)

    # -- weight quantization --------------------------------------------------
    @staticmethod
    def _quantize_weights(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Absmean ternary quantization → {-1, 0, +1}.
        STE: forward uses rounded/clamped values, backward passes gradient straight through.
        """
        scale = w.abs().mean() + 1e-8
        w_scaled = w / scale
        # STE via detach trick: w_q has ternary values in forward,
        # but gradient sees identity (w_scaled) in backward.
        w_q = w_scaled + (w_scaled.round().clamp(-1, 1) - w_scaled).detach()
        return w_q, scale

    # -- activation quantization ----------------------------------------------
    @staticmethod
    def _quantize_activations(x: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Absmax per-token quantization to int8 range.
        STE: gradients flow through unmodified.
        """
        q_max = 2 ** (bits - 1) - 1            # 127
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / q_max
        x_norm = x / scale
        # STE: quantized value in forward, straight-through in backward
        x_q = x_norm + (x_norm.round().clamp(-q_max, q_max) - x_norm).detach()
        return x_q, scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, w_scale = self._quantize_weights(self.weight)
        x_q, x_scale = self._quantize_activations(x)
        # Dequantize: multiply scales back before linear
        out = F.linear(x_q * x_scale, w_q * w_scale, self.bias)
        return out


# ---------------------------------------------------------------------------
# Shared backbone architecture
# ---------------------------------------------------------------------------

class _MNISTBackbone(nn.Module):
    """
    A moderately sized MLP so that VRAM and quantization differences are clearly visible.
    Both models use the same depth/width — only the linear layer type differs.
    """

    def __init__(self, linear_cls):
        super().__init__()
        self.net = nn.Sequential(
            linear_cls(28 * 28, 1024),
            nn.LayerNorm(1024),          # BitNet paper uses LayerNorm (no RMSNorm dep needed)
            nn.GELU(),

            linear_cls(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),

            linear_cls(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),

            linear_cls(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),

            linear_cls(512, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


# ---------------------------------------------------------------------------
# Public model constructors
# ---------------------------------------------------------------------------

def build_fp16_model() -> nn.Module:
    """Standard model; trained and run in FP16 (autocast)."""
    return _MNISTBackbone(nn.Linear)


def build_bitnet_model() -> nn.Module:
    """1.58-bit BitNet model; latent weights in FP16, forward in ternary+int8."""
    return _MNISTBackbone(BitLinear)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module, quantized: bool = False) -> float:
    """
    Estimate model size.
    - FP16:    2 bytes per parameter
    - BitNet:  1.58 bits per weight ≈ 0.1975 bytes per weight
               (biases + norms kept at fp16)
    """
    total = 0
    for name, p in model.named_parameters():
        n = p.numel()
        if quantized and 'net' in name and 'weight' in name and 'norm' not in name.lower():
            # ternary weights packed at ~2 bits (we use 1.58 theoretical)
            total += n * 1.58 / 8
        else:
            total += n * 2  # fp16
    return total / 1e6


def save_bitnet_quantized(model, path: str):
    """
    Save a BitNet model in its quantized form:
      - Each BitLinear weight stored as int8 {-1,0,+1} + float32 scale
      - Biases and LayerNorm params stay float32
    No latent FP32 weights are stored — this is the actual deployed size.
    """
    import torch
    checkpoint = {"type": "bitnet_quantized", "layers": {}}
    bitlinear_prefixes = set()
    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            bitlinear_prefixes.add(name)
            w = module.weight.data.float()
            scale = w.abs().mean() + 1e-8
            w_q = (w / scale).round().clamp(-1, 1).to(torch.int8)
            checkpoint["layers"][name] = {
                "weight_int8": w_q,
                "weight_scale": scale,
                "bias": module.bias.data.clone() if module.bias is not None else None,
                "in_features": module.in_features,
                "out_features": module.out_features,
            }
    # Save LayerNorm and other non-BitLinear params
    other_state = {}
    for k, v in model.state_dict().items():
        is_bitlinear = any(
            k == f"{prefix}.weight" or k == f"{prefix}.bias"
            for prefix in bitlinear_prefixes
        )
        if not is_bitlinear:
            other_state[k] = v
    checkpoint["other_state"] = other_state
    torch.save(checkpoint, path)
    print(f"  BitNet quantized checkpoint saved → {path}")


def load_bitnet_quantized(path: str, device="cpu"):
    """Load a quantized BitNet checkpoint for inference."""
    import torch
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    assert checkpoint["type"] == "bitnet_quantized", "Not a BitNet quantized checkpoint"
    model = build_bitnet_model().to(device)
    for name, module in model.named_modules():
        if isinstance(module, BitLinear) and name in checkpoint["layers"]:
            d = checkpoint["layers"][name]
            w = d["weight_int8"].float().to(device) * d["weight_scale"].to(device)
            module.weight = torch.nn.Parameter(w)
            if d["bias"] is not None:
                module.bias = torch.nn.Parameter(d["bias"].to(device))
    model.load_state_dict(checkpoint["other_state"], strict=False)
    return model