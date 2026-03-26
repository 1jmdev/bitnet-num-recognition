#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

__device__ inline float decode_ternary(uint8_t packed, int shift) {
    const uint8_t code = (packed >> shift) & 0x3;
    if (code == 1) {
        return 1.0f;
    }
    if (code == 2) {
        return -1.0f;
    }
    return 0.0f;
}

__global__ void bitnet_linear_kernel(
    const float* input,
    const uint8_t* packed_weight,
    const float* weight_scale,
    const float* bias,
    float* output,
    int batch_size,
    int out_features,
    int in_features,
    int packed_cols,
    bool has_bias
) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch_size || col >= out_features) {
        return;
    }

    const float* input_row = input + row * in_features;
    const uint8_t* weight_row = packed_weight + col * packed_cols;

    float absmax = 0.0f;
    for (int feature_idx = 0; feature_idx < in_features; ++feature_idx) {
        absmax = fmaxf(absmax, fabsf(input_row[feature_idx]));
    }

    const float qmax = 127.0f;
    const float act_scale = fmaxf(absmax / qmax, 1e-8f);
    float acc = 0.0f;

    for (int packed_idx = 0; packed_idx < packed_cols; ++packed_idx) {
        const uint8_t packed = weight_row[packed_idx];
        const int base_feature = packed_idx * 4;

        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const int feature_idx = base_feature + lane;
            if (feature_idx < in_features) {
                const float quantized = nearbyintf(input_row[feature_idx] / act_scale);
                const float clamped = fminf(fmaxf(quantized, -127.0f), 127.0f);
                const float weight = decode_ternary(packed, lane * 2);
                acc += (clamped * act_scale) * weight;
            }
        }
    }

    acc *= weight_scale[0];
    if (has_bias) {
        acc += bias[col];
    }
    output[row * out_features + col] = acc;
}

}  // namespace

torch::Tensor bitnet_linear_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias,
    int64_t in_features
) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(packed_weight.is_cuda(), "packed_weight must be CUDA");
    TORCH_CHECK(weight_scale.is_cuda(), "weight_scale must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(packed_weight.scalar_type() == at::kByte, "packed_weight must be uint8");
    TORCH_CHECK(weight_scale.scalar_type() == at::kFloat, "weight_scale must be float32");
    TORCH_CHECK(input.dim() == 2, "input must be 2D [batch, in_features]");

    auto input_contig = input.contiguous();
    auto packed_contig = packed_weight.contiguous();
    auto scale_contig = weight_scale.contiguous();

    const auto batch_size = static_cast<int>(input_contig.size(0));
    const auto out_features = static_cast<int>(packed_contig.size(0));
    const auto packed_cols = static_cast<int>(packed_contig.size(1));

    auto output = torch::zeros({batch_size, out_features}, input.options());

    const int threads = 128;
    const dim3 block(threads);
    const dim3 grid((out_features + threads - 1) / threads, batch_size);

    const float* bias_ptr = nullptr;
    torch::Tensor bias_contig;
    const bool has_bias = bias.has_value();
    if (has_bias) {
        bias_contig = bias.value().contiguous();
        TORCH_CHECK(bias_contig.is_cuda(), "bias must be CUDA");
        TORCH_CHECK(bias_contig.scalar_type() == at::kFloat, "bias must be float32");
        bias_ptr = bias_contig.data_ptr<float>();
    }

    bitnet_linear_kernel<<<grid, block, 0, at::cuda::getDefaultCUDAStream()>>>(
        input_contig.data_ptr<float>(),
        packed_contig.data_ptr<uint8_t>(),
        scale_contig.data_ptr<float>(),
        bias_ptr,
        output.data_ptr<float>(),
        batch_size,
        out_features,
        static_cast<int>(in_features),
        packed_cols,
        has_bias
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
