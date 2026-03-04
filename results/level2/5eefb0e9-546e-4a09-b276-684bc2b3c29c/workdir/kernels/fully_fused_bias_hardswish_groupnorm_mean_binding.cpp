
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fully_fused_bias_hardswish_groupnorm_mean_launcher(
    float* output,
    const float* input,
    const float* conv_bias,
    const float* gn_gamma,
    const float* gn_beta,
    int num_groups,
    float eps);

torch::Tensor fully_fused_bias_hardswish_groupnorm_mean_forward(
    torch::Tensor input,
    torch::Tensor conv_bias,
    torch::Tensor gn_gamma,
    torch::Tensor gn_beta,
    int num_groups,
    float eps) {
    
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(conv_bias.is_cuda(), "Conv bias must be a CUDA tensor");
    TORCH_CHECK(conv_bias.is_contiguous(), "Conv bias must be contiguous");
    TORCH_CHECK(conv_bias.dtype() == torch::kFloat32, "Conv bias must be float32");
    
    TORCH_CHECK(gn_gamma.is_cuda(), "GN gamma must be a CUDA tensor");
    TORCH_CHECK(gn_gamma.is_contiguous(), "GN gamma must be contiguous");
    TORCH_CHECK(gn_gamma.dtype() == torch::kFloat32, "GN gamma must be float32");
    
    TORCH_CHECK(gn_beta.is_cuda(), "GN beta must be a CUDA tensor");
    TORCH_CHECK(gn_beta.is_contiguous(), "GN beta must be contiguous");
    TORCH_CHECK(gn_beta.dtype() == torch::kFloat32, "GN beta must be float32");
    
    // Create output tensor (B, C)
    auto output = torch::empty({input.size(0), input.size(1)}, input.options());
    
    // Call CUDA launcher
    fully_fused_bias_hardswish_groupnorm_mean_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        gn_gamma.data_ptr<float>(),
        gn_beta.data_ptr<float>(),
        num_groups,
        eps
    );
    
    return output;
}

void register_fully_fused_bias_hardswish_groupnorm_mean(pybind11::module& m) {
    m.def("fully_fused_bias_hardswish_groupnorm_mean_forward", 
          &fully_fused_bias_hardswish_groupnorm_mean_forward,
          "Fully fused Bias + HardSwish + GroupNorm + Mean pooling",
          py::arg("input"),
          py::arg("conv_bias"),
          py::arg("gn_gamma"),
          py::arg("gn_beta"),
          py::arg("num_groups"),
          py::arg("eps"));
}

REGISTER_BINDING(fully_fused_bias_hardswish_groupnorm_mean, 
                 register_fully_fused_bias_hardswish_groupnorm_mean);
