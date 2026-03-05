// PyTorch binding for fused bias addition, clamp, softmax, and scale
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_clamp_softmax_scale_launcher(float* output, const float* input, const float* bias, const float* scale);

torch::Tensor fused_bias_clamp_softmax_scale_forward(torch::Tensor input, torch::Tensor bias, torch::Tensor scale) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({32, 64, 32, 64, 64}), "Input shape must be (32, 64, 32, 64, 64)");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.sizes() == torch::IntArrayRef({64}), "Bias shape must be (64)");
    
    TORCH_CHECK(scale.is_cuda(), "Scale must be a CUDA tensor");
    TORCH_CHECK(scale.is_contiguous(), "Scale must be contiguous");
    TORCH_CHECK(scale.dtype() == torch::kFloat32, "Scale must be float32");
    TORCH_CHECK(scale.sizes() == torch::IntArrayRef({1, 64, 1, 1, 1}), "Scale shape must be (1, 64, 1, 1, 1)");
    
    auto output = torch::empty_like(input);
    
    fused_bias_clamp_softmax_scale_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias.data_ptr<float>(), scale.data_ptr<float>());
    
    return output;
}

void register_fused_bias_clamp_softmax_scale(pybind11::module& m) {
    m.def("fused_bias_clamp_softmax_scale_forward", &fused_bias_clamp_softmax_scale_forward, "Fused Bias Addition, Clamp, Softmax, and Scale Forward");
}

REGISTER_BINDING(fused_bias_clamp_softmax_scale, register_fused_bias_clamp_softmax_scale);