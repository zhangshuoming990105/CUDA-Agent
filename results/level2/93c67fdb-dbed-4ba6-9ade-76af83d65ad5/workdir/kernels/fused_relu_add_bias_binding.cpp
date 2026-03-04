#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_relu_add_bias_launcher(float* output, const float* input, const float* extra_bias, cudaStream_t stream);

torch::Tensor fused_relu_add_bias_forward(torch::Tensor input, torch::Tensor extra_bias) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(extra_bias.is_cuda(), "Extra bias must be a CUDA tensor");
    TORCH_CHECK(extra_bias.is_contiguous(), "Extra bias must be contiguous");
    TORCH_CHECK(extra_bias.dtype() == torch::kFloat32, "Extra bias must be float32");
    TORCH_CHECK(extra_bias.sizes() == torch::IntArrayRef({128, 1, 1}), "Extra bias shape must be (128, 1, 1)");
    
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_relu_add_bias_launcher(output.data_ptr<float>(), input.data_ptr<float>(), extra_bias.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_relu_add_bias(pybind11::module& m) {
    m.def("fused_relu_add_bias_forward", &fused_relu_add_bias_forward, 
          "Fused ReLU + Extra Bias forward",
          py::arg("input"),
          py::arg("extra_bias"));
}

REGISTER_BINDING(fused_relu_add_bias, register_fused_relu_add_bias);
