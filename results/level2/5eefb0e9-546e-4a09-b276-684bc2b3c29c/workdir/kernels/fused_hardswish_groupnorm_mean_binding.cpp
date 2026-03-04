
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_hardswish_groupnorm_mean_launcher(
    float* output,
    const float* input,
    const float* gamma,
    const float* beta,
    int num_groups,
    float eps);

torch::Tensor fused_hardswish_groupnorm_mean_forward(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    float eps) {
    
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(gamma.is_cuda(), "Gamma must be a CUDA tensor");
    TORCH_CHECK(gamma.is_contiguous(), "Gamma must be contiguous");
    TORCH_CHECK(gamma.dtype() == torch::kFloat32, "Gamma must be float32");
    
    TORCH_CHECK(beta.is_cuda(), "Beta must be a CUDA tensor");
    TORCH_CHECK(beta.is_contiguous(), "Beta must be contiguous");
    TORCH_CHECK(beta.dtype() == torch::kFloat32, "Beta must be float32");
    
    // Create output tensor (B, C)
    auto output = torch::empty({input.size(0), input.size(1)}, input.options());
    
    // Call CUDA launcher
    fused_hardswish_groupnorm_mean_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        num_groups,
        eps
    );
    
    return output;
}

void register_fused_hardswish_groupnorm_mean(pybind11::module& m) {
    m.def("fused_hardswish_groupnorm_mean_forward", &fused_hardswish_groupnorm_mean_forward,
          "Fused HardSwish + GroupNorm + Mean pooling",
          py::arg("input"),
          py::arg("gamma"),
          py::arg("beta"),
          py::arg("num_groups"),
          py::arg("eps"));
}

REGISTER_BINDING(fused_hardswish_groupnorm_mean, register_fused_hardswish_groupnorm_mean);
