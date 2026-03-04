#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_layer_norm_launcher(const float* input, const float* weight, const float* bias, float* output);

torch::Tensor fused_layer_norm_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.numel() == 128, "Weight must have 128 elements");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.numel() == 128, "Bias must have 128 elements");
    
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_layer_norm_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>()
    );
    
    return output;
}

void register_fused_layer_norm(pybind11::module& m) {
    m.def("fused_layer_norm_forward", &fused_layer_norm_forward,
          "Fused Layer Norm Forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"));
}

REGISTER_BINDING(fused_layer_norm, register_fused_layer_norm);
