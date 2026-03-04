#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_gemm_launcher(float* output, const float* gemm_out, 
                                        const float* scale, const float* bn_weight, 
                                        const float* bn_bias, const float* running_mean, 
                                        const float* running_var, float eps);

torch::Tensor fused_post_gemm_forward(torch::Tensor gemm_out, 
                                      torch::Tensor scale, 
                                      torch::Tensor bn_weight, 
                                      torch::Tensor bn_bias, 
                                      torch::Tensor running_mean, 
                                      torch::Tensor running_var, 
                                      float eps) {
    TORCH_CHECK(gemm_out.is_cuda(), "gemm_out must be CUDA tensor");
    TORCH_CHECK(gemm_out.is_contiguous(), "gemm_out must be contiguous");
    TORCH_CHECK(gemm_out.dtype() == torch::kFloat32, "gemm_out must be float32");
    
    auto output = torch::empty_like(gemm_out);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_post_gemm_launcher(output.data_ptr<float>(),
                            gemm_out.data_ptr<float>(),
                            scale.data_ptr<float>(),
                            bn_weight.data_ptr<float>(),
                            bn_bias.data_ptr<float>(),
                            running_mean.data_ptr<float>(),
                            running_var.data_ptr<float>(),
                            eps);
    
    return output;
}

void register_fused_post_gemm(pybind11::module& m) {
    m.def("fused_post_gemm_forward", &fused_post_gemm_forward, 
          "Fused post-GEMM operation (scale + batch norm)",
          py::arg("gemm_out"),
          py::arg("scale"),
          py::arg("bn_weight"),
          py::arg("bn_bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
}

REGISTER_BINDING(fused_post_gemm, register_fused_post_gemm);