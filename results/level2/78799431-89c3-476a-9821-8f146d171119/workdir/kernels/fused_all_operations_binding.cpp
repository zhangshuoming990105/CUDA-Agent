#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void fused_all_operations_launcher(float* output, const float* x_gemm, const float* bias, 
                                             const float* subtract_param, const float* x_orig);

torch::Tensor fused_all_operations_forward(torch::Tensor x_gemm, torch::Tensor bias, 
                                          torch::Tensor subtract_param, torch::Tensor x_orig) {
    // Input validation
    TORCH_CHECK(x_gemm.is_cuda(), "Input x_gemm must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Input bias must be a CUDA tensor");
    TORCH_CHECK(subtract_param.is_cuda(), "Input subtract_param must be a CUDA tensor");
    TORCH_CHECK(x_orig.is_cuda(), "Input x_orig must be a CUDA tensor");
    
    TORCH_CHECK(x_gemm.is_contiguous(), "Input x_gemm must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "Input bias must be contiguous");
    TORCH_CHECK(subtract_param.is_contiguous(), "Input subtract_param must be contiguous");
    TORCH_CHECK(x_orig.is_contiguous(), "Input x_orig must be contiguous");
    
    TORCH_CHECK(x_gemm.dtype() == torch::kFloat32, "Input x_gemm must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Input bias must be float32");
    TORCH_CHECK(subtract_param.dtype() == torch::kFloat32, "Input subtract_param must be float32");
    TORCH_CHECK(x_orig.dtype() == torch::kFloat32, "Input x_orig must be float32");
    
    auto output = torch::empty_like(x_orig);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_all_operations_launcher(output.data_ptr<float>(), 
                                 x_gemm.data_ptr<float>(),
                                 bias.data_ptr<float>(),
                                 subtract_param.data_ptr<float>(),
                                 x_orig.data_ptr<float>());
    
    return output;
}

void register_fused_all_operations(pybind11::module& m) {
    m.def("fused_all_operations_forward", &fused_all_operations_forward, 
          "Fully fused operations after GEMM",
          py::arg("x_gemm"),
          py::arg("bias"),
          py::arg("subtract_param"),
          py::arg("x_orig"));
}

// Auto-register
REGISTER_BINDING(fused_all_operations, register_fused_all_operations);
