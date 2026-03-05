
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_scale_residual_launcher(
    const float* matmul_out,
    const float* bias,
    float* output,
    int batch_size,
    int out_features,
    cudaStream_t stream);

torch::Tensor fused_bias_scale_residual_forward(
    torch::Tensor matmul_out,
    torch::Tensor bias,
    int batch_size,
    int out_features) {
    
    // Input validation
    TORCH_CHECK(matmul_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(matmul_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(matmul_out.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    
    auto output = torch::empty_like(matmul_out);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_bias_scale_residual_launcher(
        matmul_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features,
        stream);
    
    return output;
}

void register_fused_bias_scale_residual(pybind11::module& m) {
    m.def("fused_bias_scale_residual_forward", &fused_bias_scale_residual_forward,
          "Fused bias addition, scaling, and residual forward",
          py::arg("matmul_out"),
          py::arg("bias"),
          py::arg("batch_size"),
          py::arg("out_features"));
}

REGISTER_BINDING(fused_bias_scale_residual, register_fused_bias_scale_residual);
