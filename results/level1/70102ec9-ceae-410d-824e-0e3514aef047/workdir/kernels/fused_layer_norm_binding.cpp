// Use this two headers to replace torch/extension.h for faster compilation
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void fused_layer_norm_launcher(float* output, const float* input,
                                          const float* gamma, const float* beta,
                                          cudaStream_t stream);

// PyTorch wrapper
torch::Tensor fused_layer_norm_forward(torch::Tensor input, 
                                        torch::Tensor gamma, 
                                        torch::Tensor beta) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(gamma.is_cuda(), "Gamma must be a CUDA tensor");
    TORCH_CHECK(beta.is_cuda(), "Beta must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(gamma.is_contiguous(), "Gamma must be contiguous");
    TORCH_CHECK(beta.is_contiguous(), "Beta must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(gamma.dtype() == torch::kFloat32, "Gamma must be float32");
    TORCH_CHECK(beta.dtype() == torch::kFloat32, "Beta must be float32");
    
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_layer_norm_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        stream
    );
    
    return output;
}

// Registration function
void register_fused_layer_norm(pybind11::module& m) {
    m.def("fused_layer_norm_forward", &fused_layer_norm_forward, 
          "Fused Layer Norm forward pass",
          py::arg("input"),
          py::arg("gamma"),
          py::arg("beta"));
}

// Auto-register
REGISTER_BINDING(fused_layer_norm, register_fused_layer_norm);