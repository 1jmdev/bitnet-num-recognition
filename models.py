"""
models.py — Standard FP16 vs packed ternary BitNet models for MNIST benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load


TERNARY_ZERO_CODE = 0
TERNARY_POS_CODE = 1
TERNARY_NEG_CODE = 2
TERNARY_VALUES = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float32)
_BITNET_CUDA_EXTENSION = None
DEFAULT_HIDDEN_DIMS = (1024, 1024, 1024, 512)


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    hidden_dims: tuple[int, ...]
    output_dim: int


def default_model_config() -> ModelConfig:
    return ModelConfig(
        input_dim=28 * 28, hidden_dims=DEFAULT_HIDDEN_DIMS, output_dim=10
    )


def _round_hidden_dim(value: float) -> int:
    return max(32, int(round(value / 32.0) * 32))


def scale_model_config(config: ModelConfig, width_multiplier: float) -> ModelConfig:
    scaled_hidden_dims = tuple(
        _round_hidden_dim(hidden_dim * width_multiplier)
        for hidden_dim in config.hidden_dims
    )
    return ModelConfig(
        input_dim=config.input_dim,
        hidden_dims=scaled_hidden_dims,
        output_dim=config.output_dim,
    )


def model_config_to_dict(config: ModelConfig) -> dict[str, Any]:
    data = asdict(config)
    data["hidden_dims"] = list(config.hidden_dims)
    return data


def model_config_from_dict(data: dict[str, Any]) -> ModelConfig:
    return ModelConfig(
        input_dim=int(data["input_dim"]),
        hidden_dims=tuple(int(value) for value in data["hidden_dims"]),
        output_dim=int(data["output_dim"]),
    )


def _load_bitnet_cuda_extension() -> Optional[Any]:
    global _BITNET_CUDA_EXTENSION
    if _BITNET_CUDA_EXTENSION is not None:
        return _BITNET_CUDA_EXTENSION
    if not torch.cuda.is_available():
        return None

    source_dir = Path(__file__).resolve().parent
    try:
        _BITNET_CUDA_EXTENSION = load(
            name="bitnet_cuda_ext",
            sources=[
                str(source_dir / "bitnet_cuda.cpp"),
                str(source_dir / "bitnet_cuda_kernel.cu"),
            ],
            verbose=False,
        )
    except (OSError, RuntimeError):
        _BITNET_CUDA_EXTENSION = None
    return _BITNET_CUDA_EXTENSION


def has_packed_bitnet_cuda() -> bool:
    return _load_bitnet_cuda_extension() is not None


def _ternary_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = weight.abs().mean() + 1e-8
    quantized = (weight / scale).round().clamp(-1, 1)
    return quantized, scale


def _pack_ternary_row(row_codes: torch.Tensor) -> torch.Tensor:
    length = row_codes.numel()
    padded = ((length + 3) // 4) * 4
    if padded != length:
        pad = torch.zeros(padded - length, dtype=torch.uint8, device=row_codes.device)
        row_codes = torch.cat((row_codes, pad), dim=0)

    packed = row_codes[0::4].clone()
    packed |= row_codes[1::4] << 2
    packed |= row_codes[2::4] << 4
    packed |= row_codes[3::4] << 6
    return packed.contiguous()


def _pack_ternary_matrix(ternary_weight: torch.Tensor) -> torch.Tensor:
    codes = torch.zeros_like(ternary_weight, dtype=torch.uint8)
    codes = torch.where(
        ternary_weight > 0, torch.full_like(codes, TERNARY_POS_CODE), codes
    )
    codes = torch.where(
        ternary_weight < 0, torch.full_like(codes, TERNARY_NEG_CODE), codes
    )
    packed_rows = [_pack_ternary_row(row) for row in codes]
    return torch.stack(packed_rows, dim=0)


def _unpack_ternary_matrix(
    packed: torch.Tensor, in_features: int, dtype: torch.dtype
) -> torch.Tensor:
    device = packed.device
    values = TERNARY_VALUES.to(device=device, dtype=dtype)
    shifts = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.uint8)
    expanded = ((packed.unsqueeze(-1) >> shifts) & 0x3).reshape(packed.size(0), -1)
    expanded = expanded[:, :in_features].long()
    return values[expanded]


def _quantize_activation_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    qmax = 127.0
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    x_int = torch.clamp(torch.round(x / scale), min=-127, max=127).to(torch.int8)
    return x_int, scale


@dataclass
class PackedTernaryWeight:
    packed: torch.Tensor
    scale: torch.Tensor
    in_features: int
    out_features: int

    @classmethod
    def from_float(cls, weight: torch.Tensor) -> "PackedTernaryWeight":
        ternary, scale = _ternary_quantize(weight.detach().float())
        packed = _pack_ternary_matrix(ternary)
        return cls(
            packed=packed,
            scale=scale.detach().float().reshape(1),
            in_features=weight.shape[1],
            out_features=weight.shape[0],
        )


class BitLinearTrain(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = fan_in**-0.5 if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    @staticmethod
    def _quantize_activations(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_max = 127
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / q_max
        x_norm = x / scale
        x_q = x_norm + (x_norm.round().clamp(-q_max, q_max) - x_norm).detach()
        return x_q, scale

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w_scale = self.weight.abs().mean() + 1e-8
        w_scaled = self.weight / w_scale
        w_q = w_scaled + (w_scaled.round().clamp(-1, 1) - w_scaled).detach()
        x_q, x_scale = self._quantize_activations(input)
        return F.linear(x_q * x_scale, w_q * w_scale, self.bias)


class BitLinearInference(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        packed_cols = (in_features + 3) // 4
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "packed_weight",
            torch.zeros(out_features, packed_cols, dtype=torch.uint8),
        )
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    def load_packed_weight(self, packed_weight: PackedTernaryWeight) -> None:
        self.packed_weight = packed_weight.packed.contiguous()
        self.weight_scale = packed_weight.scale.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flattened = x.view(x.size(0), -1)
        extension = _load_bitnet_cuda_extension()
        if extension is not None and flattened.is_cuda and self.packed_weight.is_cuda:
            output = extension.bitnet_linear(
                flattened.to(dtype=torch.float32),
                self.packed_weight,
                self.weight_scale,
                self.bias,
                self.in_features,
            )
            return output.to(dtype=x.dtype)

        x_int, x_scale = _quantize_activation_int8(flattened)
        quantized_input = x_int.to(dtype=torch.float32) * x_scale.to(
            dtype=torch.float32
        )
        weight = _unpack_ternary_matrix(
            self.packed_weight, self.in_features, quantized_input.dtype
        )
        out = F.linear(
            quantized_input,
            weight * self.weight_scale.to(dtype=quantized_input.dtype),
            self.bias,
        )
        return out.to(dtype=x.dtype)


class _MNISTBackbone(nn.Module):
    def __init__(self, linear_cls, config: ModelConfig):
        super().__init__()
        self.config = config
        layers: list[nn.Module] = []
        in_features = config.input_dim
        for hidden_dim in config.hidden_dims:
            layers.extend(
                [
                    linear_cls(in_features, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                ]
            )
            in_features = hidden_dim
        layers.append(linear_cls(in_features, config.output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


def build_fp16_model(config: Optional[ModelConfig] = None) -> nn.Module:
    return _MNISTBackbone(nn.Linear, config or default_model_config())


def build_bitnet_model(config: Optional[ModelConfig] = None) -> nn.Module:
    return _MNISTBackbone(BitLinearTrain, config or default_model_config())


def build_bitnet_inference_model(config: Optional[ModelConfig] = None) -> nn.Module:
    return _MNISTBackbone(BitLinearInference, config or default_model_config())


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module, quantized: bool = False) -> float:
    total = 0.0
    for name, p in model.named_parameters():
        n = p.numel()
        if (
            quantized
            and "net" in name
            and "weight" in name
            and "norm" not in name.lower()
        ):
            total += n * 1.58 / 8
        else:
            total += n * p.element_size()
    for _, buffer in model.named_buffers():
        total += buffer.numel() * buffer.element_size()
    return total / 1e6


def config_param_count(config: ModelConfig) -> int:
    layer_dims = (config.input_dim, *config.hidden_dims, config.output_dim)
    total = 0
    for in_features, out_features in zip(layer_dims, layer_dims[1:]):
        total += in_features * out_features
        total += out_features
        if out_features != config.output_dim:
            total += out_features * 2
    return total


def exported_bitnet_size_mb(model: nn.Module) -> float:
    total = 0.0
    for module in model.modules():
        if isinstance(module, BitLinearTrain):
            total += (module.weight.numel() + 3) // 4
            total += 4
            if module.bias is not None:
                total += module.bias.numel() * module.bias.element_size()
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                total += module.weight.numel() * module.weight.element_size()
            if module.bias is not None:
                total += module.bias.numel() * module.bias.element_size()
    return total / 1e6


def choose_bitnet_config_for_size(
    target_size_mb: float,
    base_config: Optional[ModelConfig] = None,
    max_width_multiplier: float = 8.0,
) -> ModelConfig:
    config = base_config or default_model_config()
    best_config = config
    best_size = exported_bitnet_size_mb(build_bitnet_model(config))

    low = 1.0
    high = max_width_multiplier
    for _ in range(18):
        width_multiplier = (low + high) / 2.0
        candidate = scale_model_config(config, width_multiplier)
        candidate_size = exported_bitnet_size_mb(build_bitnet_model(candidate))
        if candidate_size <= target_size_mb:
            best_config = candidate
            best_size = candidate_size
            low = width_multiplier
        else:
            high = width_multiplier

    if best_size > target_size_mb:
        return config
    return best_config


def choose_bitnet_config_for_param_ratio(
    base_config: Optional[ModelConfig] = None,
    max_param_ratio: float = 2.0,
) -> ModelConfig:
    config = base_config or default_model_config()
    target_params = config_param_count(config) * max_param_ratio
    best_config = config

    low = 1.0
    high = 8.0
    for _ in range(18):
        width_multiplier = (low + high) / 2.0
        candidate = scale_model_config(config, width_multiplier)
        candidate_params = config_param_count(candidate)
        if candidate_params <= target_params:
            best_config = candidate
            low = width_multiplier
        else:
            high = width_multiplier

    return best_config


def save_bitnet_quantized(model: nn.Module, path: str):
    config = getattr(model, "config", default_model_config())
    checkpoint = {
        "type": "bitnet_quantized",
        "config": model_config_to_dict(config),
        "layers": {},
        "other_state": {},
    }
    bitlinear_prefixes = set()
    for name, module in model.named_modules():
        if isinstance(module, BitLinearTrain):
            bitlinear_prefixes.add(name)
            packed = PackedTernaryWeight.from_float(module.weight.data)
            checkpoint["layers"][name] = {
                "weight_packed": packed.packed.cpu(),
                "weight_scale": packed.scale.cpu(),
                "bias": module.bias.detach().cpu() if module.bias is not None else None,
                "in_features": module.in_features,
                "out_features": module.out_features,
            }
    for key, value in model.state_dict().items():
        is_bitlinear = any(
            key == f"{prefix}.weight" or key == f"{prefix}.bias"
            for prefix in bitlinear_prefixes
        )
        if not is_bitlinear:
            checkpoint["other_state"][key] = value.cpu()
    torch.save(checkpoint, path)
    print(f"  BitNet quantized checkpoint saved → {path}")


def save_fp16_checkpoint(model: nn.Module, path: str) -> None:
    config = getattr(model, "config", default_model_config())
    checkpoint = {
        "type": "fp16_state_dict",
        "config": model_config_to_dict(config),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path)


def load_fp16_checkpoint(path: str, device: str = "cpu") -> nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and checkpoint.get("type") == "fp16_state_dict":
        config = model_config_from_dict(checkpoint["config"])
        state_dict = checkpoint["state_dict"]
    else:
        config = default_model_config()
        state_dict = checkpoint

    model = build_fp16_model(config).to(device)
    model.load_state_dict(state_dict)
    return model


def load_bitnet_quantized(path: str, device: str = "cpu") -> nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint["type"] != "bitnet_quantized":
        raise ValueError("Not a BitNet quantized checkpoint")

    config = model_config_from_dict(
        checkpoint.get("config", model_config_to_dict(default_model_config()))
    )
    model = build_bitnet_inference_model(config).to(device)
    for name, module in model.named_modules():
        if isinstance(module, BitLinearInference) and name in checkpoint["layers"]:
            layer = checkpoint["layers"][name]
            packed_weight = PackedTernaryWeight(
                packed=layer["weight_packed"].to(device),
                scale=layer["weight_scale"].to(device),
                in_features=layer["in_features"],
                out_features=layer["out_features"],
            )
            module.load_packed_weight(packed_weight)
            if layer["bias"] is not None and module.bias is not None:
                module.bias.data.copy_(
                    layer["bias"].to(device=device, dtype=module.bias.dtype)
                )
    model.load_state_dict(checkpoint["other_state"], strict=False)
    return model
