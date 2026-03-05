#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void fused_bias_groupnorm_swish_launcher(
    const float* x,
    const float* gemm_bias,
    const float* gn_weight,
    const float* gn_bias,
    const float* multiply_weight,
    float* output,
    cudaStream_t stream);

// PyTorch wrapper
torch::Tensor fused_bias_groupnorm_swish_forward(
    torch::Tensor x,
    torch::Tensor gemm_bias,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    torch::Tensor multiply_weight) {
    
    // Input validation
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(gemm_bias.is_cuda(), "GEMM bias must be a CUDA tensor");
    TORCH_CHECK(gemm_bias.is_contiguous(), "GEMM bias must be contiguous");
    TORCH_CHECK(gemm_bias.dtype() == torch::kFloat32, "GEMM bias must be float32");
    
    TORCH_CHECK(gn_weight.is_cuda(), "GroupNorm weight must be a CUDA tensor");
    TORCH_CHECK(gn_weight.is_contiguous(), "GroupNorm weight must be contiguous");
    TORCH_CHECK(gn_weight.dtype() == torch::kFloat32, "GroupNorm weight must be float32");
    
    TORCH_CHECK(gn_bias.is_cuda(), "GroupNorm bias must be a CUDA tensor");
    TORCH_CHECK(gn_bias.is_contiguous(), "GroupNorm bias must be contiguous");
    TORCH_CHECK(gn_bias.dtype() == torch::kFloat32, "GroupNorm bias must be float32");
    
    TORCH_CHECK(multiply_weight.is_cuda(), "Multiply weight must be a CUDA tensor");
    TORCH_CHECK(multiply_weight.is_contiguous(), "Multiply weight must be contiguous");
    TORCH_CHECK(multiply_weight.dtype() == torch::kFloat32, "Multiply weight must be float32");
    
    auto output = torch::empty_like(x);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_bias_groupnorm_swish_launcher(
        x.data_ptr<float>(),
        gemm_bias.data_ptr<float>(),
        gn_weight.data_ptr<float>(),
        gn_bias.data_ptr<float>(),
        multiply_weight.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

// Registration function
void register_fused_bias_groupnorm_swish(pybind11::module& m) {
    m.def("fused_bias_groupnorm_swish_forward", &fused_bias_groupnorm_swish_forward,
          "Fused Bias + GroupNorm + Swish + Multiply + Swish forward",
          py::arg("x"),
          py::arg("gemm_bias"),
          py::arg("gn_weight"),
          py::arg("gn_bias"),
          py::arg("multiply_weight"));
}

// Auto-register
REGISTER_BINDING(fused_bias_groupnorm_swish, register_fused_bias_groupnorm_swish);
