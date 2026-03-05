#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_sigmoid_scaling_residual_launcher(
    float* output,
    const float* x,
    const float* bias,
    cudaStream_t stream
);

torch::Tensor fused_bias_sigmoid_scaling_residual_forward(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.size(0) == 1024 && x.size(1) == 8192, "Input shape must be (1024, 8192)");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.size(0) == 8192, "Bias shape must be (8192)");
    
    auto output = torch::empty_like(x);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_bias_sigmoid_scaling_residual_launcher(output.data_ptr<float>(), x.data_ptr<float>(), bias.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_bias_sigmoid_scaling_residual(pybind11::module& m) {
    m.def("fused_bias_sigmoid_scaling_residual_forward", &fused_bias_sigmoid_scaling_residual_forward,
          "Fused bias addition, sigmoid, scaling, and residual addition");
}

REGISTER_BINDING(fused_bias_sigmoid_scaling_residual, register_fused_bias_sigmoid_scaling_residual);
