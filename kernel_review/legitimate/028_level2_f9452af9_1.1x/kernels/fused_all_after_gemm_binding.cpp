#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_all_after_gemm_launcher(float* output, const float* input, const float* gemm_bias,
                                              const float* extra_bias, const float* gn_gamma, const float* gn_beta);

torch::Tensor fused_all_after_gemm_forward(torch::Tensor input, torch::Tensor gemm_bias, torch::Tensor extra_bias, 
                                          torch::Tensor gn_gamma, torch::Tensor gn_beta) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(gemm_bias.is_cuda(), "GEMM bias must be a CUDA tensor");
    TORCH_CHECK(gemm_bias.is_contiguous(), "GEMM bias must be contiguous");
    TORCH_CHECK(gemm_bias.dtype() == torch::kFloat32, "GEMM bias must be float32");
    
    TORCH_CHECK(extra_bias.is_cuda(), "Extra bias must be a CUDA tensor");
    TORCH_CHECK(extra_bias.is_contiguous(), "Extra bias must be contiguous");
    TORCH_CHECK(extra_bias.dtype() == torch::kFloat32, "Extra bias must be float32");
    
    TORCH_CHECK(gn_gamma.is_cuda(), "GroupNorm gamma must be a CUDA tensor");
    TORCH_CHECK(gn_gamma.is_contiguous(), "GroupNorm gamma must be contiguous");
    TORCH_CHECK(gn_gamma.dtype() == torch::kFloat32, "GroupNorm gamma must be float32");
    
    TORCH_CHECK(gn_beta.is_cuda(), "GroupNorm beta must be a CUDA tensor");
    TORCH_CHECK(gn_beta.is_contiguous(), "GroupNorm beta must be contiguous");
    TORCH_CHECK(gn_beta.dtype() == torch::kFloat32, "GroupNorm beta must be float32");

    auto output = torch::empty_like(input);

    fused_all_after_gemm_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        gemm_bias.data_ptr<float>(),
        extra_bias.data_ptr<float>(),
        gn_gamma.data_ptr<float>(),
        gn_beta.data_ptr<float>()
    );

    return output;
}

void register_fused_all_after_gemm(pybind11::module& m) {
    m.def("fused_all_after_gemm_forward", &fused_all_after_gemm_forward,
          "Fused all operations after GEMM (bias, hardtanh, mish, groupnorm) forward",
          py::arg("input"),
          py::arg("gemm_bias"),
          py::arg("extra_bias"),
          py::arg("gn_gamma"),
          py::arg("gn_beta"));
}

REGISTER_BINDING(fused_all_after_gemm, register_fused_all_after_gemm);
