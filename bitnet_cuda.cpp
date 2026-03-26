#include <torch/extension.h>

torch::Tensor bitnet_linear_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias,
    int64_t in_features
);

torch::Tensor bitnet_linear(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias,
    int64_t in_features
) {
    if (!input.is_cuda()) {
        throw std::runtime_error("bitnet_linear: input must be a CUDA tensor");
    }
    return bitnet_linear_cuda(input, packed_weight, weight_scale, bias, in_features);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bitnet_linear", &bitnet_linear, "Packed ternary BitNet linear (CUDA)");
}
