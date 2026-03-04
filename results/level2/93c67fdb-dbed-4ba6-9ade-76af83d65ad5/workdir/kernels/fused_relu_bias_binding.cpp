#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_relu_bias_launcher(float* output, const float* input, const float* bias, cudaStream_t stream);

torch::Tensor fused_relu_bias_forward(torch::Tensor input, torch::Tensor bias) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.sizes() == torch::IntArrayRef({128, 1, 1}), "Bias shape must be (128, 1, 1)");
    
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_relu_bias_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_relu_bias(pybind11::module& m) {
    m.def("fused_relu_bias_forward", &fused_relu_bias_forward, 
          "Fused ReLU + Bias forward",
          py::arg("input"),
          py::arg("bias"));
}

REGISTER_BINDING(fused_relu_bias, register_fused_relu_bias);
